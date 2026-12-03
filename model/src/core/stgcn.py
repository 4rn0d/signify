"""ST-GCN pour les signes isoles, reconstruit pour les 1000 signes d ASL Citizen
(1er decembre).

Le premier ST-GCN du projet datait de la phase a 100 signes et n avait jamais
ete entraine. Celui-ci part de ce qu on sait maintenant :

- Les erreurs sont des sosies faits au meme endroit (77.5 % des erreurs
  partagent l emplacement majeur ASL-LEX) : le graphe doit relier les doigts
  entre eux ET au visage, pas seulement suivre les os. D ou un graphe
  APPRIS par-dessus le squelette (AAGCN, Shi et al. 2019) : une matrice
  libre par type de voisinage, a zero au depart, donc l entrainement part du
  squelette et ajoute les liens utiles (bout du pouce et bout de l index,
  bout du doigt et menton), qu aucun os ne joint.
- Trois types de voisinage, comme le ST-GCN (Yan et al. 2018) : le point
  lui-meme, son parent (vers le nez), ses enfants. L ancien n en avait qu un.
- Chaque point recoit plus que sa position. La forme de la main est relative
  a la main : les points de main portent aussi leur ecart a leur propre
  poignet. Os (point moins parent) et mouvement (frame moins la precedente)
  sont les flux classiques en plus du squelette (Shi et al. 2019 ; SL-GCN,
  Jiang et al. 2021), donnes ici comme canaux d UN modele plutot que comme
  modeles separes a moyenner : un entrainement au lieu de quatre.
- Une main ecartee par le filtrage vaut zero, drapeau a 0. Or zero est un
  vrai endroit (le milieu des epaules) : tout canal derive est donc masque
  par la presence. Pas d os vers un parent absent, pas de mouvement a
  travers une disparition.
- Convolutions temporelles multi-echelles a goulot (CTR-GCN, Chen et al.
  2021) : deux dilatations, un max-pool et une branche 1x1, chacune au quart
  des canaux. Moins cher qu une convolution de noyau 9 pleine largeur, et
  deux echelles de temps.
- Les clips commencent et finissent au repos (signe median : 28 des 80
  frames) : la lecture est l attention sur le temps qui a debloque le GRU et
  sert le TCN, pas une moyenne.
- Les colonnes construites a la main (23 scalaires derives, 26 de forme de
  main) passent par un petit flux a part, joint avant l attention : elles
  valaient +5.9 points au GRU de WLASL, et s en passer est une autre question.

Precision : le tronc peut tourner en bfloat16 (precision="mixed_bfloat16").
La RTX 4060 multiplie le bf16 deux fois plus vite que le TF32 et deplace deux
fois moins d octets ; le bf16 garde l exposant du float32, donc pas de mise a
l echelle de la perte. Les features du squelette, l attention et la tete
restent en float32.

Ordre des points : main gauche (21, ordre COCO-WholeBody), main droite (21),
les 9 points de pose (nez, epaules, coudes, poignets, hanches), puis les
points du visage quand l entree en porte (--face : 20 points apres la pose).
"""

import numpy as np
import tensorflow as tf
import keras
from tensorflow.keras import layers

HAND_JOINTS = 21
POSE_JOINTS = 9
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = range(POSE_JOINTS)

# Parent de chaque point de main, ordre COCO-WholeBody : pouce 1-4, index 5-8,
# majeur 9-12, annulaire 13-16, auriculaire 17-20, tous partant du poignet (0).
HAND_PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
POSE_PARENT = {L_SH: NOSE, R_SH: NOSE, L_EL: L_SH, R_EL: R_SH, L_WR: L_EL,
               R_WR: R_EL, L_HIP: L_SH, R_HIP: R_SH}

# bone_motion : l os d une frame moins le meme os a la precedente, le
# quatrieme flux de SL-GCN (Jiang et al. 2021). Absent du modele par defaut ;
# sert aux modeles a une seule vue (--gcn-inputs bone_motion).
INPUT_CHANNELS = {"pos": 2, "rel": 2, "bone": 2, "motion": 2, "bone_motion": 2}


def node_count(face_points=0):
    return 2 * HAND_JOINTS + POSE_JOINTS + face_points


def skeleton_parents(face_points=0):
    """Le parent de chaque point (-1 pour la racine, le nez) : un seul arbre.

    Le poignet d une main pend au poignet du modele de pose du meme cote
    (COCO-WholeBody range la main gauche de la personne en premier, comme
    son poignet gauche) : les deux estimations du meme point sont reliees.
    Les points du visage pendent au nez.
    """
    pose0 = 2 * HAND_JOINTS
    parents = [-1] * node_count(face_points)
    for side, wrist in ((0, L_WR), (1, R_WR)):
        offset = side * HAND_JOINTS
        for joint, parent in enumerate(HAND_PARENT):
            parents[offset + joint] = offset + parent if parent >= 0 else pose0 + wrist
    for child, parent in POSE_PARENT.items():
        parents[pose0 + child] = pose0 + parent
    for point in range(face_points):
        parents[pose0 + POSE_JOINTS + point] = pose0 + NOSE
    return parents


def partition_adjacency(face_points=0):
    """(3, V, V) : soi, vers l interieur (un point recueille ses enfants), vers
    l exterieur (un point recueille son parent). L agregation est
    y[w] = somme_v A[v, w] x[v], chaque colonne divisee par le nombre de
    points qu elle recueille."""
    parents = skeleton_parents(face_points)
    size = len(parents)
    inward = np.zeros((size, size), np.float32)
    outward = np.zeros((size, size), np.float32)
    for child, parent in enumerate(parents):
        if parent >= 0:
            inward[child, parent] = 1.0          # le parent recueille son enfant
            outward[parent, child] = 1.0         # l enfant recueille son parent

    def normalise(a):
        degree = a.sum(axis=0, keepdims=True)
        return np.where(degree > 0, a / np.maximum(degree, 1.0), 0.0).astype(np.float32)

    return np.stack([np.eye(size, dtype=np.float32), normalise(inward), normalise(outward)])


@keras.saving.register_keras_serializable(package="signify")
class SkeletonFeatures(layers.Layer):
    """Colonnes brutes par frame -> (frames, points, canaux), toujours en float32.

    Colonnes (RTMPose, 2 coordonnees) : main gauche 0-41, main droite 42-83,
    drapeaux de presence 84-85, pose a partir de 86 (puis les points du
    visage s il y en a), et les deux confiances de main en dernier avec
    `confidence`. Canaux, dans l ordre : ceux de `inputs` parmi pos, rel,
    bone, motion, bone_motion (2 chacun), puis presence et confiance. Tout ce qui depend
    d une position vaut zero la ou le point est absent.
    """

    def __init__(self, raw_dim, face_points=0, confidence=True,
                 inputs=("pos", "rel", "bone", "motion"), **kwargs):
        kwargs.pop("dtype", None)
        super().__init__(dtype="float32", **kwargs)
        self.raw_dim, self.face_points = int(raw_dim), int(face_points)
        self.confidence = bool(confidence)
        self.inputs = tuple(inputs)
        unknown = set(self.inputs) - set(INPUT_CHANNELS)
        if unknown:
            raise ValueError(f"entrees du squelette inconnues : {sorted(unknown)}")
        hands = 2 * HAND_JOINTS
        points = hands + POSE_JOINTS + self.face_points
        pose_start = 2 * hands + 2
        columns = ([2 * j for j in range(hands)]
                   + [pose_start + 2 * p for p in range(POSE_JOINTS + self.face_points)])
        if max(columns) + 1 >= self.raw_dim:
            raise ValueError(f"{self.raw_dim} colonnes brutes ne contiennent pas {points} points")
        self.x_index = columns
        self.y_index = [c + 1 for c in columns]
        self.hand_flags = [2 * hands] * HAND_JOINTS + [2 * hands + 1] * HAND_JOINTS
        self.hand_conf = ([self.raw_dim - 2] * HAND_JOINTS + [self.raw_dim - 1] * HAND_JOINTS
                          if self.confidence else self.hand_flags)
        self.parents = skeleton_parents(self.face_points)
        # rel : les points de main par rapport a leur propre poignet (la forme
        # de la main, ou qu elle soit), ceux du visage par rapport au nez ; les
        # points de pose n ont pas d ancre a eux (ils sont deja relatifs aux
        # epaules).
        anchors = ([0] * HAND_JOINTS + [HAND_JOINTS] * HAND_JOINTS
                   + [-1] * POSE_JOINTS + [hands + NOSE] * self.face_points)
        self.anchor_index = [a if a >= 0 else i for i, a in enumerate(anchors)]
        self.anchor_mask = np.array([0.0 if a < 0 else 1.0 for a in anchors], np.float32)
        self.parent_index = [p if p >= 0 else i for i, p in enumerate(self.parents)]
        self.parent_mask = np.array([0.0 if p < 0 else 1.0 for p in self.parents], np.float32)

    @property
    def channels(self):
        return sum(INPUT_CHANNELS[name] for name in self.inputs) + 2

    def call(self, raw):
        raw = tf.cast(raw, "float32")
        pos = tf.stack([tf.gather(raw, self.x_index, axis=-1),
                        tf.gather(raw, self.y_index, axis=-1)], axis=-1)       # b t v 2
        # Mains : le drapeau du filtrage (> 0.5 resiste au bruit de 0.01 de
        # l augmentation). Pose et visage : un point qui n est pas a
        # l origine, aucun vrai point ne tombant a moins de 0.1 largeur
        # d epaules du milieu des epaules, et une frame sans personne valant
        # zero partout.
        hand_present = tf.cast(tf.gather(raw, self.hand_flags, axis=-1) > 0.5, "float32")
        other = pos[:, :, 2 * HAND_JOINTS:]
        other_present = tf.cast(tf.reduce_sum(tf.abs(other), axis=-1) > 0.1, "float32")
        present = tf.concat([hand_present, other_present], axis=-1)              # b t v
        pos = pos * present[..., None]
        pieces = []
        for name in self.inputs:
            if name == "pos":
                pieces.append(pos)
            elif name == "rel":
                anchor = tf.gather(pos, self.anchor_index, axis=2)
                both = present * tf.gather(present, self.anchor_index, axis=2) * self.anchor_mask
                pieces.append((pos - anchor) * both[..., None])
            elif name in ("bone", "bone_motion"):
                parent = tf.gather(pos, self.parent_index, axis=2)
                both = present * tf.gather(present, self.parent_index, axis=2) * self.parent_mask
                bone = (pos - parent) * both[..., None]
                if name == "bone":
                    pieces.append(bone)
                else:
                    # L os doit exister aux deux frames : pas de mouvement a
                    # travers une disparition, comme pour motion.
                    step = (bone[:, 1:] - bone[:, :-1]) * (both[:, 1:] * both[:, :-1])[..., None]
                    pieces.append(tf.concat([tf.zeros_like(bone[:, :1]), step], axis=1))
            elif name == "motion":
                step = pos[:, 1:] - pos[:, :-1]
                both = present[:, 1:] * present[:, :-1]
                step = step * both[..., None]
                pieces.append(tf.concat([tf.zeros_like(pos[:, :1]), step], axis=1))
        hand_conf = tf.gather(raw, self.hand_conf, axis=-1) * hand_present
        confidence = tf.concat([hand_conf, other_present], axis=-1)
        pieces += [present[..., None], confidence[..., None]]
        return tf.concat(pieces, axis=-1)

    def get_config(self):
        return {**super().get_config(), "raw_dim": self.raw_dim,
                "face_points": self.face_points, "confidence": self.confidence,
                "inputs": list(self.inputs)}


@keras.saving.register_keras_serializable(package="signify")
class AdaptiveGraphConv(layers.Layer):
    """Un pas dans l espace : pour chaque type de voisinage k, recueillir le
    long de (A_k + B_k), puis une projection 1x1 ; somme sur k.

    A_k est la partition fixe du squelette, B_k une matrice libre (V, V) qui
    part de zero (`adaptive`). L ordre des deux produits garde le moins cher :
    recueillir d abord quand les canaux augmentent, projeter d abord sinon.
    """

    def __init__(self, units, face_points=0, adaptive=True, **kwargs):
        super().__init__(**kwargs)
        self.units, self.face_points = int(units), int(face_points)
        self.adaptive = bool(adaptive)
        self.partition = partition_adjacency(self.face_points)

    def build(self, input_shape):
        k, v, _ = self.partition.shape
        channels = int(input_shape[-1])
        self.gather_first = channels <= self.units
        self.kernel = self.add_weight(name="kernel", shape=(k, channels, self.units),
                                      initializer="glorot_uniform")
        self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")
        self.free = (self.add_weight(name="free", shape=(k, v, v), initializer="zeros")
                     if self.adaptive else None)

    def call(self, x):
        a = tf.constant(self.partition)
        if self.free is not None:
            a = a + tf.cast(self.free, "float32")
        a = tf.cast(a, x.dtype)
        kernel = tf.cast(self.kernel, x.dtype)
        if self.gather_first:
            h = tf.einsum("btvc,kvw->btkwc", x, a)
            y = tf.einsum("btkwc,kco->btwo", h, kernel)
        else:
            h = tf.einsum("btvc,kco->btkvo", x, kernel)
            y = tf.einsum("btkvo,kvw->btwo", h, a)
        return y + tf.cast(self.bias, x.dtype)

    def get_config(self):
        return {**super().get_config(), "units": self.units,
                "face_points": self.face_points, "adaptive": self.adaptive}


@keras.saving.register_keras_serializable(package="signify")
class NodeMean(layers.Layer):
    """(b, t, v, c) -> (b, t, c) : la moyenne sur les points."""

    def call(self, x):
        return tf.reduce_mean(x, axis=2)


@keras.saving.register_keras_serializable(package="signify")
class FlattenNodes(layers.Layer):
    """(b, t, v, c) <-> (b, t, v*c), pour la BatchNorm d entree par point et canal."""

    def __init__(self, nodes=0, channels=0, inverse=False, **kwargs):
        super().__init__(**kwargs)
        self.nodes, self.channels, self.inverse = int(nodes), int(channels), bool(inverse)

    def call(self, x):
        shape = tf.shape(x)
        if self.inverse:
            return tf.reshape(x, [shape[0], shape[1], self.nodes, self.channels])
        return tf.reshape(x, [shape[0], shape[1], self.nodes * self.channels])

    def compute_output_shape(self, input_shape):
        if self.inverse:
            return (input_shape[0], input_shape[1], self.nodes, self.channels)
        return (input_shape[0], input_shape[1], self.nodes * self.channels)

    def get_config(self):
        return {**super().get_config(), "nodes": self.nodes, "channels": self.channels,
                "inverse": self.inverse}


def temporal_unit(x, channels, stride, name, policy):
    """Convolution temporelle multi-echelle (CTR-GCN) : quatre branches au
    quart des canaux — noyau 5 a dilatation 1 et 2, un max-pool, un 1x1 —
    reunies.

    TensorFlow refuse un pas en meme temps qu une dilatation : les branches
    dilatees convoluent au pas 1, puis sont moyennees dans le temps.
    """
    branch = channels // 4
    outputs = []
    for dilation in (1, 2):
        y = layers.Conv2D(branch, 1, name=f"{name}_d{dilation}_in", dtype=policy)(x)
        y = layers.BatchNormalization(name=f"{name}_d{dilation}_in_bn", dtype=policy)(y)
        y = layers.ReLU(name=f"{name}_d{dilation}_in_relu", dtype=policy)(y)
        y = layers.Conv2D(branch, (5, 1), dilation_rate=(dilation, 1), padding="same",
                          name=f"{name}_d{dilation}", dtype=policy)(y)
        if stride > 1:
            y = layers.AveragePooling2D((stride, 1), name=f"{name}_d{dilation}_pool",
                                        dtype=policy)(y)
        outputs.append(layers.BatchNormalization(name=f"{name}_d{dilation}_bn",
                                                 dtype=policy)(y))
    y = layers.Conv2D(branch, 1, name=f"{name}_max_in", dtype=policy)(x)
    y = layers.BatchNormalization(name=f"{name}_max_in_bn", dtype=policy)(y)
    y = layers.ReLU(name=f"{name}_max_in_relu", dtype=policy)(y)
    y = layers.MaxPooling2D((3, 1), strides=(stride, 1), padding="same",
                            name=f"{name}_max", dtype=policy)(y)
    outputs.append(layers.BatchNormalization(name=f"{name}_max_bn", dtype=policy)(y))
    y = layers.Conv2D(channels - 3 * branch, 1, strides=(stride, 1),
                      name=f"{name}_point", dtype=policy)(x)
    outputs.append(layers.BatchNormalization(name=f"{name}_point_bn", dtype=policy)(y))
    return layers.Concatenate(name=f"{name}_join", dtype=policy)(outputs)


def stgcn_trunk(inputs, raw_dim, face_points=0, confidence=True,
                channels=(64, 64, 128, 128, 256, 256), strides=(1, 1, 2, 1, 2, 1),
                adaptive=True, dropout=0.2, skeleton_inputs=("pos", "rel", "bone", "motion"),
                precision="float32"):
    """La partie graphe : colonnes brutes -> (b, frames / prod(strides),
    channels[-1]), moyenne sur les points. L appelant ajoute la lecture et la
    tete."""
    if len(channels) != len(strides):
        raise ValueError("un pas par bloc")
    if any(c % 4 for c in channels):
        raise ValueError("largeurs de bloc multiples de 4 (quatre branches temporelles)")
    policy = None if precision == "float32" else precision
    skeleton = SkeletonFeatures(raw_dim, face_points, confidence, skeleton_inputs,
                                name="skeleton")
    x = skeleton(inputs)
    nodes, width = node_count(face_points), skeleton.channels
    # Une BatchNorm par point et par canal (data_bn du ST-GCN) : le mouvement
    # d un bout de doigt et la position d une hanche n ont pas la meme echelle.
    x = FlattenNodes(nodes, width, name="skeleton_flat")(x)
    x = layers.BatchNormalization(name="skeleton_bn")(x)
    x = FlattenNodes(nodes, width, inverse=True, name="skeleton_nodes")(x)
    for i, (units, stride) in enumerate(zip(channels, strides)):
        name = f"gcn{i}"
        if stride == 1 and x.shape[-1] == units:
            residual = x
        else:
            residual = layers.Conv2D(units, 1, strides=(stride, 1), name=f"{name}_res",
                                     dtype=policy)(x)
            residual = layers.BatchNormalization(name=f"{name}_res_bn", dtype=policy)(residual)
        y = AdaptiveGraphConv(units, face_points, adaptive, name=f"{name}_graph",
                              dtype=policy)(x)
        y = layers.BatchNormalization(name=f"{name}_graph_bn", dtype=policy)(y)
        inner = (x if x.shape[-1] == units else
                 layers.BatchNormalization(name=f"{name}_inner_bn", dtype=policy)(
                     layers.Conv2D(units, 1, name=f"{name}_inner", dtype=policy)(x)))
        y = layers.ReLU(name=f"{name}_graph_relu", dtype=policy)(
            layers.Add(name=f"{name}_graph_add", dtype=policy)([y, inner]))
        y = temporal_unit(y, units, stride, f"{name}_time", policy)
        if dropout:
            # Des canaux entiers, comme le SpatialDropout1D du TCN : frames et
            # points voisins se ressemblent trop pour que retirer des valeurs
            # isolees serve a quelque chose.
            y = layers.SpatialDropout2D(dropout, name=f"{name}_drop", dtype=policy)(y)
        x = layers.ReLU(name=f"{name}_out", dtype=policy)(
            layers.Add(name=f"{name}_add", dtype=policy)([y, residual]))
    x = NodeMean(name="joint_mean", dtype=policy)(x)
    # Retour au float32 avant l attention et la tete.
    return layers.Activation("linear", dtype="float32", name="to_float32")(x)
