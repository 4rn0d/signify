"""Entraine un GRU sur les sequences WLASL, en validation croisee par signeur.

Pourquoi k-fold plutot qu'un decoupage train/val/test : avec 9 a 16 clips par
glose, un ensemble de validation ferait ~3 clips par classe. Choisir l'epoch
d'arret sur un signal aussi bruite revient a tirer au sort, et cela amputerait
encore l'entrainement. En k-fold, chaque clip est teste exactement une fois et
on obtient un ecart-type — indispensable ici, puisque sur l'alphabet des ecarts
de 0.2 point se sont reveles etre du bruit (+-0.58).

Budget d'epochs FIXE, identique pour tous les folds. Utiliser le fold de test
pour arreter l'entrainement serait une fuite deguisee en rigueur.

Les folds sont construits par SIGNEUR : les decoupages officiels de WLASL
partagent 93% de leurs signeurs entre train et test, ce qui mesure en partie
la reconnaissance de personnes plutot que de signes.
"""

import argparse
import collections
import concurrent.futures
import csv
import ctypes
import gc
import time
import types
import glob
import hashlib
import inspect
import json
import os
import pickle

import sys

import numpy as np

# timebase est un voisin de ce fichier ; sous `python -I` le dossier du script
# n est plus dans le chemin d import, d ou cet ajout explicite.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timebase  # noqa: E402
import stgcn  # noqa: E402
from stgcn import stgcn_trunk  # noqa: E402
import tensorflow as tf
import keras
from tensorflow.keras import layers, models


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATURES_DIR = os.path.join(PROJECT_ROOT, "data", "wlasl", "features")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "wlasl", "download_manifest.json")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "models", "wlasl", "wlasl_kfold.json")


def results_path_for(features_dir):
    """aslc_kfold*.json pour ASL Citizen, wlasl_kfold*.json sinon.

    Le contenu dit deja d ou il vient (features_dir) ; le nom le dit aussi,
    pour qu un coup d oeil au dossier models/ ne melange pas les deux phases.
    """
    if features_dir and "asl_citizen" in os.path.normpath(features_dir):
        return os.path.join(PROJECT_ROOT, "models", "aslc_kfold.json")
    return RESULTS_PATH

# Mediane 69 frames, p75 87. 80 couvre la majorite sans trop de remplissage.
MAX_LEN = 80

HAND_POINTS = 21


class Layout:
    """Disposition du vecteur de features, selon l extracteur utilise.

    MediaPipe donne 3 coordonnees par point (x, y, z) soit 155 colonnes ;
    RTMPose n en donne que 2 (x, y) soit 104. Toutes les fonctions qui
    indexent les mains, les drapeaux ou la pose doivent donc connaitre le
    nombre de coordonnees, sinon elles lisent les mauvaises colonnes — sans
    lever d erreur, en degradant simplement le resultat.
    """

    # Groupes de colonnes de queue a echanger au miroir, en decalage depuis
    # le DEBUT de la queue : (gauche, droite, largeur). Une colonne de queue
    # qui n y figure pas ne suivrait pas sa main quand l image est retournee.
    TAIL_GROUPS = {
        2: [(0, 1, 1)],                      # confiance par main
        12: [(0, 1, 1), (2, 7, 5)],          # + 5 bouts de doigts par main
    }

    def __init__(self, coords, tail=0):
        self.coords = coords
        self.tail = tail                  # colonnes ajoutees en fin de vecteur
        self.hand_block = HAND_POINTS * coords
        self.left_flag = self.hand_block * 2
        self.right_flag = self.left_flag + 1
        self.pose_start = self.left_flag + 2
        self.face_points = 0              # --face : points du visage apres la pose

    @classmethod
    def from_dim(cls, dim):
        """Deduit la disposition du nombre de colonnes.

        NE PEUT PAS deviner un tail : 106 colonnes se lisent aussi bien comme
        "9 points de pose + 2 colonnes de confiance" que comme "10 points de
        pose", et le second ferait negater x sur les confiances au miroir.
        Quand un tail existe, la disposition doit etre passee explicitement.
        """
        for coords in (3, 2):
            pose_points = (dim - HAND_POINTS * coords * 2 - 2) / coords
            if pose_points == int(pose_points) and pose_points > 0:
                return cls(coords)
        raise ValueError(f"disposition inconnue pour {dim} colonnes")

    def pose_points(self, dim):
        return (dim - self.tail - self.pose_start) // self.coords


# Disposition MediaPipe, conservee pour les constantes historiques.
HAND_BLOCK = HAND_POINTS * 3          # 63
LEFT_HAND = slice(0, HAND_BLOCK)
RIGHT_HAND = slice(HAND_BLOCK, HAND_BLOCK * 2)
LEFT_FLAG = HAND_BLOCK * 2
RIGHT_FLAG = HAND_BLOCK * 2 + 1
POSE_START = HAND_BLOCK * 2 + 2

# POSE_KEYPOINTS = [nez, epauleG, epauleD, coudeG, coudeD, poignetG, poignetD,
#                   hancheG, hancheD] -> paires gauche/droite a echanger.
POSE_MIRROR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8)]
POSE_POINTS_BASE = 9

# --face : 20 des 68 points du visage (disposition iBUG-68 de COCO-WholeBody,
# extraits avec extract.py --face), symetriques deux a deux : machoire et
# menton, sourcils, nez, coins des yeux, contour et centre de la bouche. Ils
# sont ranges JUSTE APRES les 9 points de pose, avant la queue : pour le reste
# du code ce sont des points de pose de plus (Layout.from_dim les deduit, le
# miroir negate deja leur x), et la queue de confiance reste en fin de vecteur.
FACE_SUBSET = (0, 4, 8, 12, 16, 19, 24, 27, 30, 33, 36, 39, 42, 45,
               48, 51, 54, 57, 62, 66)
# Paires gauche/droite (iBUG-68) ; les autres points sont sur l axe du visage.
FACE_MIRROR_PAIRS = [(FACE_SUBSET.index(a), FACE_SUBSET.index(b))
                     for a, b in ((0, 16), (4, 12), (19, 24), (36, 45), (39, 42), (48, 54))]
# Cibles des distances doigt-visage : la ou les signes jumeaux different
# (GOOD au menton, THANK-YOU a la bouche...).
FACE_TARGETS = ((8,), (51, 57), (30,), (27,), (19, 24))   # menton, bouche, nez, yeux, sourcils


_SEQUENCE_MEMO = {}


def cached_sequences(variants, features_dir, use_cache=True, **options):
    """load_sequences, mis en cache sur disque et en memoire.

    Le chargement lit les 12 270 fichiers d ASL Citizen un par un (22 s rien
    que pour les lire depuis WSL, a travers le pont vers le disque Windows),
    les recale a 30 fps et les fenetre : ~2 min par run, et deux fois par run
    (cible puis echafaudage). Le resultat ne depend que des options, des
    fichiers et du code de chargement : la cle les couvre tous (noms, tailles
    et dates des fichiers, source de load_sequences et de timebase), donc un
    fichier ou une ligne de code changes refont le cache au lieu de le
    reprendre. Le cache vit a cote du dossier de features, deja hors git.
    """
    folder = os.path.abspath(features_dir or FEATURES_DIR)
    if not use_cache:
        return load_sequences(variants, features_dir, **options)
    listing = [(os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p)))
               for p in sorted(glob.glob(os.path.join(folder, "*.npz")))]
    manifest = (int(os.path.getmtime(MANIFEST_PATH))
                if os.path.exists(MANIFEST_PATH) else None)
    source = inspect.getsource(load_sequences) + inspect.getsource(timebase)
    key = hashlib.sha256(json.dumps(
        [variants, sorted(options.items()), listing, manifest, source]).encode("utf-8")
    ).hexdigest()[:16]
    if key in _SEQUENCE_MEMO:
        return _SEQUENCE_MEMO[key]
    path = os.path.join(os.path.dirname(folder), "load_cache", f"sequences_{key}.pkl")
    started = time.perf_counter()
    if os.path.exists(path):
        with open(path, "rb") as handle:
            records = pickle.load(handle)
        print(f"sequences reprises du cache ({len(records)} clips, "
              f"{time.perf_counter() - started:.0f} s)", flush=True)
    else:
        records = load_sequences(variants, features_dir, **options)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "wb") as handle:
            pickle.dump(records, handle, protocol=5)
        os.replace(path + ".tmp", path)
        print(f"sequences chargees et mises en cache ({len(records)} clips, "
              f"{time.perf_counter() - started:.0f} s)", flush=True)
    _SEQUENCE_MEMO[key] = records
    return records


def load_sequences(variants="all", features_dir=None, metadata_only=False,
                   with_confidence=False, with_meta=False, with_tips=False,
                   with_face=False):
    """variants : 'all', 'dominant' (variante majoritaire seulement) ou
    'split' (chaque variante devient une classe a part).

    WLASL etiquette plusieurs gestes differents sous une meme glose : 19 des
    50 gloses ont plusieurs variation_id, et 15 d'entre elles n'ont aucune
    variante majoritaire a 75%. Le modele apprend donc des exemples qui se
    contredisent. 'dominant' supprime la contradiction en perdant 14% des
    clips ; 'split' la supprime sans rien perdre, au prix de classes plus
    nombreuses et plus petites.
    """
    # Le manifeste WLASL porte les variation_id. ASL Citizen n en a pas besoin
    # (ses variantes sont des gloses numerotees) et WLASL n est plus utilise :
    # son absence ne doit pas empecher de charger autre chose.
    variation = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            variation = {
                r["video_id"]: r.get("variation_id", 0)
                for r in json.load(handle)
            }

    records = []
    for path in sorted(glob.glob(os.path.join(features_dir or FEATURES_DIR, "*.npz"))):
        data = np.load(path, allow_pickle=True)
        video_id = str(data["video_id"])
        meta = None

        # Un clip horodate (ASL Citizen) passe par timebase : grille a 30 fps
        # puis 80 frames centrees sur le signe, exactement comme la demo
        # traite un enregistrement. Les memes indices s appliquent a TOUS les
        # tableaux du clip, sinon confiances et coordonnees se decaleraient.
        # Le centrage lit les poignets et coudes de POSE, que gate_hands ne
        # touche pas : le calculer avant ou apres le filtrage revient au meme.
        take = None
        if not metadata_only and "stamps" in data.files:
            grid = timebase.resample_indices(data["stamps"])
            take = grid[timebase.window_indices(data["features"][grid])]

        def pick(array):
            return array if take is None else array[take]

        if metadata_only:
            vector = None
        else:
            vector = pick(data["features"].astype(np.float32))
            if with_face:
                if "face" not in data.files:
                    raise ValueError(
                        f"{os.path.basename(path)} ne contient pas de visage : "
                        f"--face demande une extraction faite avec extract.py --face.")
                # Apres la pose, AVANT toute queue (voir FACE_SUBSET).
                face = pick(data["face"].astype(np.float32))[:, list(FACE_SUBSET)]
                vector = np.concatenate([vector, face.reshape(len(face), -1)], axis=1)
            if with_tips:
                if "hand_point_scores" not in data.files:
                    raise ValueError(
                        f"{os.path.basename(path)} ne contient pas "
                        f"hand_point_scores. --tip-confidence demande une "
                        f"extraction faite avec --raw."
                    )
                tips = pick(data["hand_point_scores"].astype(np.float32))
                # 21 points par main, bouts aux indices 4, 8, 12, 16, 20
                picked = [t + offset for offset in (0, HAND_POINTS)
                          for t in (4, 8, 12, 16, 20)]
                vector = np.concatenate([vector, tips[:, picked]], axis=1)

            if with_meta:
                for field in ("hand_scores", "hand_inside", "hand_conflict"):
                    if field not in data.files:
                        raise ValueError(
                            f"{os.path.basename(path)} ne contient pas {field}. "
                            f"Le filtrage a l entrainement demande une extraction "
                            f"faite avec --raw."
                        )
                meta = {
                    "hand_scores": pick(data["hand_scores"].astype(np.float32)),
                    "hand_inside": pick(data["hand_inside"].astype(np.float32)),
                    "hand_conflict": pick(data["hand_conflict"].astype(bool)),
                }

            if with_confidence:
                if "hand_scores" not in data.files:
                    raise ValueError(
                        f"{os.path.basename(path)} ne contient pas hand_scores. "
                        f"--confidence demande une extraction faite apres l ajout "
                        f"de ce champ (data/wlasl/features_rtm07 et apres)."
                    )
                # En QUEUE du vecteur : inserees au milieu, elles decaleraient
                # pose_start et tous les indices codes en dur.
                vector = np.concatenate(
                    [vector, pick(data["hand_scores"].astype(np.float32))], axis=1)

        records.append(
            {
                "features": vector,
                "gloss": str(data["gloss"]),
                "signer_id": int(data["signer_id"]),
                "video_id": video_id,
                "variation_id": int(variation.get(video_id, 0)),
                # Rang de frequence d usage ASL-LEX (ASL Citizen) ; None pour
                # WLASL, qui n en a pas.
                "rank": int(data["rank"]) if "rank" in data.files else None,
                "meta": meta,
            }
        )

    if variants == "all":
        return records

    if variants == "split":
        for record in records:
            record["gloss"] = f"{record['gloss']}_v{record['variation_id']}"
        return records

    # dominant : on garde, par glose, la variante la plus representee —
    # pas forcement variation_id 0 (candy est a 7 contre 11 dans l'autre sens).
    by_gloss = collections.defaultdict(collections.Counter)
    for record in records:
        by_gloss[record["gloss"]][record["variation_id"]] += 1

    keep = {g: counts.most_common(1)[0][0] for g, counts in by_gloss.items()}
    return [r for r in records if r["variation_id"] == keep[r["gloss"]]]


def compute_device(deterministic):
    """'gpu' ou 'cpu', et le determinisme si demande.

    Le GPU ne calcule pas exactement les memes nombres que le CPU, et par
    defaut il ne les calcule meme pas deux fois de la meme facon : --only-fold
    ne reproduirait plus un fold interrompu au bit pres. enable_op_determinism
    retablit la reproductibilite, a un certain cout en vitesse.

    L appareil est inscrit dans chaque resultat : deux architectures ne se
    comparent que mesurees sur le meme, et merge_kfold refuse de recoller des
    folds venus de deux appareils.
    """
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    return "gpu" if tf.config.list_physical_devices("GPU") else "cpu"


def top_glosses(records, n):
    """Les n premieres gloses : par rang ASL-LEX si les clips en portent un.

    WLASL ne portait pas de rang : on prenait les n gloses les plus
    fournies, ce qui avait un sens quand les comptes allaient de 5 a 40. Dans
    ASL Citizen chaque signe a ~30 clips, et "les plus fournies" ne veut plus
    rien dire ; le vocabulaire y est choisi par frequence d usage chez les
    signeurs sourds (ASL-LEX), et ce rang est stocke dans chaque clip.

    Un ensemble ou certains clips ont un rang et d autres non est refuse :
    melanger les deux criteres choisirait un vocabulaire que personne n a
    decide.
    """
    ranked = {r["gloss"]: r["rank"] for r in records if r.get("rank") is not None}
    unranked = {r["gloss"] for r in records if r.get("rank") is None}
    if ranked and unranked:
        raise ValueError(
            f"{len(ranked)} gloses avec un rang ASL-LEX et {len(unranked)} sans : "
            f"dossiers melanges ?")
    if ranked:
        return set(sorted(ranked, key=lambda g: (ranked[g], g))[:n])
    counts = collections.Counter(r["gloss"] for r in records)
    return {g for g, _ in counts.most_common(n)}


def pad_sequence(sequence, max_len=MAX_LEN):
    """Tronque au centre si trop long, complete par des zeros sinon.

    Tronquer au centre plutot qu'a la fin : un clip contient souvent une
    amorce et un retour au repos, le signe est au milieu.
    """
    length = len(sequence)

    if length >= max_len:
        start = (length - max_len) // 2
        return sequence[start:start + max_len]

    padding = np.zeros((max_len - length, sequence.shape[1]), dtype=np.float32)
    return np.concatenate([sequence, padding], axis=0)


def mirror(batch, layout=None):
    """Miroir horizontal d'un lot de sequences.

    Negater x ne suffit pas : refleter une personne echange aussi sa main
    gauche et sa main droite, ainsi que les points de pose lateraux. Sans
    cet echange, le modele verrait une main droite rangee dans le canal
    gauche — exactement le genre d'incoherence qui avait empoisonne la
    fusion sur l'alphabet.
    """
    layout = layout or Layout.from_dim(batch.shape[-1])
    step = layout.coords

    out = batch.copy()

    left_hand = slice(0, layout.hand_block)
    right_hand = slice(layout.hand_block, layout.hand_block * 2)

    # x est la premiere coordonnee de chaque point.
    for block in (left_hand, right_hand):
        out[..., block.start:block.stop:step] *= -1.0

    # La negation de x s arrete AVANT la queue : un pas de `step` depuis
    # pose_start jusqu a la fin du vecteur tomberait sur les colonnes de
    # confiance et leur changerait le signe, sans erreur ni message.
    pose_end = batch.shape[-1] - layout.tail
    out[..., layout.pose_start:pose_end:step] *= -1.0

    # Echange des deux mains, puis des drapeaux de presence.
    left = out[..., left_hand].copy()
    out[..., left_hand] = out[..., right_hand]
    out[..., right_hand] = left

    flags = out[..., layout.left_flag].copy()
    out[..., layout.left_flag] = out[..., layout.right_flag]
    out[..., layout.right_flag] = flags

    # Echange des points de pose lateraux, puis de ceux du visage (--face),
    # ranges apres les 9 points de pose : l oeil gauche devient le droit.
    face_pairs = [(POSE_POINTS_BASE + a, POSE_POINTS_BASE + b)
                  for a, b in FACE_MIRROR_PAIRS] if layout.face_points else []
    for a, b in POSE_MIRROR_PAIRS + face_pairs:
        ia = layout.pose_start + a * step
        ib = layout.pose_start + b * step
        tmp = out[..., ia:ia + step].copy()
        out[..., ia:ia + step] = out[..., ib:ib + step]
        out[..., ib:ib + step] = tmp

    # Les colonnes de queue suivent leur main. Les oublier donnerait au modele
    # la confiance de la main droite en face des points de la gauche.
    if layout.tail:
        groups = Layout.TAIL_GROUPS.get(layout.tail)
        if groups is None:
            raise ValueError(
                f"queue de {layout.tail} colonnes sans regle d echange : "
                f"ajoute-la a Layout.TAIL_GROUPS, sinon le miroir laisserait "
                f"ces colonnes sur la mauvaise main sans lever d erreur."
            )
        base = batch.shape[-1] - layout.tail
        for left, right, width in groups:
            a = slice(base + left, base + left + width)
            b = slice(base + right, base + right + width)
            swap = out[..., a].copy()
            out[..., a] = out[..., b]
            out[..., b] = swap

    return out


def time_warp(sequence, rng, low=0.8, high=1.25):
    """Change la vitesse du signe, autour du centre de la partie reelle.

    La sequence garde sa longueur. Un facteur > 1 ralentit : le centre est
    etire et les bords sortent de la fenetre. Un facteur < 1 accelere : le
    signe se resserre au centre, et ce qui manque aux bords est la premiere ou
    la derniere frame repetee, comme timebase et la demo completent une
    fenetre qui deborde du clip.

    L ancienne version reechantillonnait les 80 frames vers int(80 x facteur)
    puis completait par des zeros. Au-dessus de 1, plafonnee a 80, elle
    rendait la fenetre intacte ; en dessous, elle tassait le signe vers le
    debut et ajoutait des zeros que la demo ne produit jamais. Elle ne faisait
    donc qu accelerer, de 0.8 a 1.0x, et ce depuis WLASL.
    """
    factor = rng.uniform(low, high)
    real = np.flatnonzero(np.any(sequence != 0, axis=1))
    # Le remplissage de WLASL, des zeros en fin de sequence, reste en place.
    length = real[-1] + 1 if len(real) else 0
    if length < 2:
        return sequence

    centre = (length - 1) / 2
    position = np.clip(centre + (np.arange(length) - centre) / factor, 0, length - 1)
    before = np.floor(position).astype(int)
    after = np.minimum(before + 1, length - 1)
    weight = (position - before)[:, None].astype(np.float32)

    out = sequence.copy()
    out[:length] = sequence[before] * (1.0 - weight) + sequence[after] * weight
    return out


def augment_batch(batch, rng, layout=None, hand_dropout=0.0):
    out = np.empty_like(batch)

    for i, sequence in enumerate(batch):
        item = sequence

        if rng.random() < 0.5:
            item = time_warp(item, rng)

        # Abandon de frames : une frame perdue est remplacee par la precedente,
        # ce que timebase fait d une webcam qui saute des images. Elle etait
        # mise a zero, pour imiter les echecs de detection de MediaPipe sur
        # WLASL ; sur ASL Citizen il n y en a aucun (0 frame nulle sur
        # 981 600), et ces zeros au milieu du clip etaient la seule chose que
        # le Masking du GRU avait a cacher, ce qui interdisait cuDNN sur GPU.
        if rng.random() < 0.3:
            drop = rng.random(len(item)) < 0.1
            drop[0] = False
            kept = np.where(drop, 0, np.arange(len(item)))
            item = item[np.maximum.accumulate(kept)]

        # Bruit leger sur les coordonnees.
        if rng.random() < 0.5:
            item = item + rng.normal(0, 0.01, item.shape).astype(np.float32)

        out[i] = item

    flip = rng.random(len(out)) < 0.5
    if flip.any():
        out[flip] = mirror(out[flip], layout)

    if hand_dropout > 0.0:
        out = drop_hand(out, rng, layout or Layout.from_dim(out.shape[-1]),
                        probability=hand_dropout)

    return out


def real_lengths(batch):
    """Longueur de la partie reelle de chaque sequence : jusqu a la derniere
    frame non nulle (le remplissage de WLASL est fait de zeros en fin)."""
    nonzero = np.any(batch != 0, axis=2)
    last = batch.shape[1] - 1 - np.argmax(nonzero[:, ::-1], axis=1)
    return np.where(nonzero.any(axis=1), last + 1, 0)


def warp_all(batch, factors, lengths):
    """time_warp applique a tout un lot d un coup, un facteur par sequence.

    Meme calcul que time_warp, clip par clip : centre de la partie reelle,
    bords repetes, remplissage intact. Un facteur de 1, ou une partie reelle
    de moins de 2 frames, laisse la sequence telle quelle.
    """
    steps = np.arange(batch.shape[1])[None, :]
    length = lengths[:, None]
    centre = (length - 1) / 2
    inside = (steps < length) & (length >= 2)
    position = np.clip(centre + (steps - centre) / factors[:, None], 0,
                       np.maximum(length - 1, 0))
    position = np.where(inside, position, steps)
    before = np.floor(position).astype(int)
    after = np.where(inside, np.minimum(before + 1, length - 1), steps)
    weight = (position - before)[..., None].astype(np.float32)
    rows = np.arange(len(batch))[:, None]
    warped = batch[rows, before] * (1.0 - weight) + batch[rows, after] * weight
    return np.where(inside[..., None], warped, batch).astype(np.float32)


def drop_frames_all(batch, drop):
    """Abandon de frames sur tout un lot : `drop` (lot, frames) dit quelles
    frames sont perdues ; chacune est remplacee par la derniere gardee."""
    drop = drop.copy()
    drop[:, 0] = False
    kept = np.where(drop, 0, np.arange(batch.shape[1])[None, :])
    return batch[np.arange(len(batch))[:, None], np.maximum.accumulate(kept, axis=1)]


def spatial_transform(batch, rng, layout, rotation=0.0, scale=0.0, shear=0.0):
    """Rotation, echelle et cisaillement 2D, tires par clip, appliques a TOUS
    les points (mains, pose, visage) autour de l origine, le milieu des
    epaules.

    Ajoute le 1er decembre pour le ST-GCN, qui memorise ses clips
    d entrainement (99 % contre 88 % sur les signeurs nouveaux) alors que
    l augmentation ne touchait jusque-la que le temps (time warp, frames
    retirees), le bruit et le miroir : rien ne changeait l angle de la
    camera, la posture ni la carrure. C est l augmentation standard des
    modeles de squelette. Lineaire et sans translation : une main absente
    (zero) le reste. Les colonnes derivees sont calculees apres, sur les
    points transformes, donc restent coherentes.
    """
    n = batch.shape[0]
    theta = np.deg2rad(rng.uniform(-rotation, rotation, n))
    factor = rng.uniform(1.0 - scale, 1.0 + scale, n)
    sx, sy = rng.uniform(-shear, shear, (2, n))
    cos, sin = np.cos(theta), np.sin(theta)
    # M = rotation @ cisaillement, puis l echelle ; un point est un vecteur
    # ligne (x, y), d ou la transposee dans l einsum.
    matrix = np.empty((n, 2, 2), np.float32)
    matrix[:, 0, 0] = (cos - sin * sy) * factor
    matrix[:, 0, 1] = (cos * sx - sin) * factor
    matrix[:, 1, 0] = (sin + cos * sy) * factor
    matrix[:, 1, 1] = (sin * sx + cos) * factor
    step = layout.coords
    pose_end = batch.shape[-1] - layout.tail
    x_cols = np.r_[np.arange(0, 2 * layout.hand_block, step),
                   np.arange(layout.pose_start, pose_end, step)]
    points = np.stack([batch[..., x_cols], batch[..., x_cols + 1]], axis=-1)
    moved = np.einsum("ntpc,ndc->ntpd", points, matrix)
    out = batch.copy()
    out[..., x_cols] = moved[..., 0]
    out[..., x_cols + 1] = moved[..., 1]
    return out


def augment_batch_fast(batch, rng, layout=None, hand_dropout=0.0, spatial=None):
    """augment_batch sans boucle Python : memes augmentations, memes
    probabilites, tirees pour tout le lot a la fois.

    La boucle clip par clip prenait ~0.9 s par epoch de pre-entrainement et
    tenait le verrou de Python : impossible a paralleliser par fils. Ici tout
    est numpy, qui libere ce verrou, et --fast-prep repartit l epoch entre
    plusieurs fils. Les tirages ne sont pas ceux d augment_batch (meme loi,
    autres nombres) : d ou une option, l ancien chemin restant le defaut.
    """
    n, frames = batch.shape[:2]
    warp = rng.random(n) < 0.5
    factors = np.where(warp, rng.uniform(0.8, 1.25, n), 1.0)
    out = warp_all(batch, factors, real_lengths(batch))

    dropping = rng.random(n) < 0.3
    out = drop_frames_all(out, (rng.random((n, frames)) < 0.1) & dropping[:, None])

    if spatial:
        # Tire seulement quand l option est la : sans elle, la suite des
        # tirages, donc chaque run d avant, reste identique.
        out = spatial_transform(out, rng, layout or Layout.from_dim(out.shape[-1]),
                                *spatial)

    noisy = rng.random(n) < 0.5
    if noisy.any():
        out[noisy] += 0.01 * rng.standard_normal(
            (int(noisy.sum()),) + out.shape[1:], dtype=np.float32)

    flip = rng.random(n) < 0.5
    if flip.any():
        out[flip] = mirror(out[flip], layout)

    if hand_dropout > 0.0:
        out = drop_hand(out, rng, layout or Layout.from_dim(out.shape[-1]),
                        probability=hand_dropout)
    return out


def add_velocity(batch):
    """Concatene les deltas image-a-image aux positions.

    Un signe se definit par le MOUVEMENT : certaines paires ne different que
    par la direction du deplacement, a configuration de main identique. Le
    GRU peut deduire la vitesse des positions successives, mais la lui donner
    explicitement lui evite de l'apprendre.

    Les frames de remplissage restent nulles des deux cotes pour que le
    masquage fonctionne encore, et la vitesse est annulee a la frontiere
    entre vraie frame et remplissage : sinon la transition produirait un
    delta enorme et purement artificiel.
    """
    real = np.abs(batch).sum(axis=2) > 0

    velocity = np.zeros_like(batch)
    velocity[:, 1:] = batch[:, 1:] - batch[:, :-1]

    valid = real[:, 1:] & real[:, :-1]
    velocity[:, 1:][~valid] = 0.0
    velocity[:, 0] = 0.0

    return np.concatenate([batch, velocity], axis=2)


def drop_z_indices(feature_dim=155):
    """Indices a garder quand on retire la profondeur.

    MediaPipe estime z depuis une seule camera, et c'est peu fiable : son
    echelle metrique variait de 39% sur une meme main lors des mesures de
    distance. Un tiers des features est donc du bruit, pour un modele qui
    n'a qu'une dizaine d'exemples par classe.
    """
    # RTMPose ne fournit pas de profondeur : il n y a rien a retirer, et les
    # indices calcules ici (3 coordonnees par point) designeraient les
    # mauvaises colonnes sans lever d erreur.
    if feature_dim != 155:
        raise ValueError(
            f"--no-z ne s applique qu aux features MediaPipe (155 colonnes), "
            f"recu {feature_dim}. Les features RTMPose sont deja en 2D."
        )

    keep = []
    for start in (0, HAND_BLOCK):
        for point in range(HAND_POINTS):
            keep += [start + point * 3, start + point * 3 + 1]

    keep += [LEFT_FLAG, RIGHT_FLAG]          # les drapeaux n'ont pas de z

    for point in range((feature_dim - POSE_START) // 3):
        keep += [POSE_START + point * 3, POSE_START + point * 3 + 1]

    return np.array(keep, dtype=np.int32)


def add_depth_proxy(batch):
    """Ajoute 4 indices de profondeur derives des coordonnees x,y FIABLES.

    MediaPipe estime z depuis une seule camera et c est peu fiable : le
    retirer gagne 7.8 points. Mais la profondeur porte du sens en ASL
    (gestes vers l avant, bras tendu). On la reconstruit donc a partir de
    ce que MediaPipe reussit bien.

    Deux indices classiques, en unites de largeur d epaules donc deja
    invariants a la distance de la personne :

    - largeur de paume (jointures 5 a 17) : une main proche parait plus
      grande. Mesure : la variation A L INTERIEUR d un clip vaut 79% de la
      variation entre clips, elle suit donc bien le mouvement.
    - longueur d avant-bras (coude a poignet) : un bras tendu vers la
      camera parait raccourci.

    4 scalaires au lieu des 42 valeurs z, tous issus de coordonnees que
    MediaPipe estime correctement.
    """
    # Cette fonction code en dur la disposition MediaPipe (3 coordonnees).
    # Sur des features RTMPose (2 coordonnees) elle lirait les mauvaises
    # colonnes sans erreur : on refuse explicitement.
    if batch.shape[-1] != 155:
        raise ValueError(
            f"add_depth_proxy attend la disposition MediaPipe a 155 colonnes, "
            f"recu {batch.shape[-1]}. Utilise add_rich_features, qui gere les "
            f"deux dispositions."
        )

    def segment(a_off, b_off):
        a = batch[..., a_off:a_off + 2]
        b = batch[..., b_off:b_off + 2]
        return np.linalg.norm(a - b, axis=-1)

    left_palm = segment(5 * 3, 17 * 3)
    right_palm = segment(HAND_BLOCK + 5 * 3, HAND_BLOCK + 17 * 3)

    # POSE_KEYPOINTS = [nez, epG, epD, coudeG, coudeD, poignetG, poignetD, ...]
    left_arm = segment(POSE_START + 3 * 3, POSE_START + 5 * 3)
    right_arm = segment(POSE_START + 4 * 3, POSE_START + 6 * 3)

    extra = np.stack([left_palm, right_palm, left_arm, right_arm], axis=-1)
    return np.concatenate([batch, extra.astype(np.float32)], axis=-1)


# Doigts MediaPipe : (base, [articulations], bout)
FINGERS = [
    (1, [1, 2, 3, 4]),      # pouce
    (5, [5, 6, 7, 8]),      # index
    (9, [9, 10, 11, 12]),   # majeur
    (13, [13, 14, 15, 16]), # annulaire
    (17, [17, 18, 19, 20]), # auriculaire
]

# Indices dans POSE_KEYPOINTS = [nez, epG, epD, coudeG, coudeD,
#                                poignetG, poignetD, hancheG, hancheD]
POSE_NOSE = 0


def gate_hands(batch, layout, scores, inside, conflict,
               threshold=0.0, soft=False, inside_threshold=0.0,
               use_conflict=False):
    """Decide quelles mains le modele voit, a partir des features brutes.

    L extraction en mode brut n ecarte rien : toutes les coordonnees sont
    ecrites et les drapeaux valent 1. C est ici que les trois filtres
    s appliquent, ce qui les rend reglables sans reextraire.

    threshold        confiance minimale pour qu une main compte
    soft             si vrai, les mains sous le seuil gardent leurs
                     COORDONNEES mais perdent leur drapeau : le modele sait
                     que la main est douteuse et dispose quand meme de sa
                     position, la confiance precisant a quel point. Si faux,
                     coordonnees ET drapeau sont mis a zero, ce que faisait
                     l extraction.

                     Garder les deux ne serait pas un filtrage doux mais une
                     absence de filtrage, le seuil n ayant alors aucun effet.
    inside_threshold part minimale des points dans l image
    use_conflict     appliquer l arbitrage des mains inventees

    Le filtrage DUR jette de l information ; le filtrage DOUX la garde et
    laisse le modele trancher. La section 7.5b a montre que lui donner une
    information vaut mieux que decider a sa place, donc la question merite
    d etre posee — elle etait jusqu ici hors de portee.
    """
    out = batch.copy()
    hand_block = layout.hand_block

    for side, (flag_index, start) in enumerate(
            ((layout.left_flag, 0), (layout.right_flag, hand_block))):
        reject = np.zeros(out.shape[:2], dtype=bool)

        if threshold > 0.0:
            reject |= scores[..., side] < threshold
        if inside_threshold > 0.0:
            reject |= inside[..., side] < inside_threshold
        if use_conflict:
            # Le conflit ne designe pas un cote : on retire celle des deux
            # qui est la plus loin de SON poignet, ce que resolve a deja
            # tranche a l extraction. Faute de ce detail ici, on ecarte la
            # moins sure des deux.
            weaker = scores[..., side] < scores[..., 1 - side]
            reject |= conflict & weaker

        if soft:
            # On garde les coordonnees ; seul le drapeau tombe, pour que le
            # modele sache que la main est douteuse sans perdre sa position.
            out[..., flag_index] = np.where(reject, 0.0, out[..., flag_index])
        else:
            out[..., start:start + hand_block] = np.where(
                reject[..., None], 0.0, out[..., start:start + hand_block])
            out[..., flag_index] = np.where(reject, 0.0, out[..., flag_index])

    return out


def interpolate_gaps(batch, layout, max_gap=3):
    """Comble les disparitions courtes d une main par interpolation lineaire.

    A seuil 0.7 une main n est annoncee que dans ~60% des frames, donc elle
    clignote au milieu d un signe et le modele recoit des zeros brutaux au
    lieu d une trajectoire. Les coordonnees manquantes ne sont PAS derivables
    par le GRU : il ne peut pas inventer ou se trouvait la main.

    On ne comble que les trous bornes des DEUX cotes par une frame presente,
    ce qui exclut naturellement le remplissage de fin de sequence. Le drapeau
    passe a 1 puisque la position est une estimation raisonnable ; c est la
    colonne de confiance, restee basse, qui dit au modele de s en defier —
    --interpolate a donc tout interet a etre utilise avec --confidence.
    """
    out = batch.copy()
    hand_block = layout.hand_block

    for sequence in range(len(out)):
        for flag_index, start in ((layout.left_flag, 0),
                                  (layout.right_flag, hand_block)):
            present = out[sequence, :, flag_index] > 0.5
            if present.sum() < 2:
                continue

            indices = np.flatnonzero(present)
            for before, after in zip(indices, indices[1:]):
                gap = after - before - 1
                if gap <= 0 or gap > max_gap:
                    continue
                left = out[sequence, before, start:start + hand_block]
                right = out[sequence, after, start:start + hand_block]
                for step in range(1, gap + 1):
                    weight = step / (gap + 1)
                    out[sequence, before + step, start:start + hand_block] = (
                        (1.0 - weight) * left + weight * right)
                    out[sequence, before + step, flag_index] = 1.0

    return out


def smooth_confidence(batch, layout, window=5):
    """Moyenne temporelle ponderee par la confiance.

    La gigue mesuree vaut 0.0359 sur les bonnes frames et 0.1408 sur les
    mauvaises : tirer les frames peu sures vers leurs voisines attaque
    directement cet ecart.

    Un GRU bidirectionnel pourrait en principe moyenner lui-meme, donc un
    lissage AVEUGLE serait une re-derivation et devrait ne rien rapporter
    (section 4). Celui-ci ne l est pas : la ponderation vient de la confiance,
    une information exterieure aux coordonnees. C est le premier cas ou la
    regle est ambigue, et c est une raison de le tester.

    Ne s applique qu aux coordonnees des mains, jamais aux drapeaux, a la pose
    ni aux confiances elles-memes.
    """
    if layout.tail != 2:
        raise ValueError("--smooth a besoin des confiances : ajoute --confidence")

    out = batch.copy()
    half = window // 2
    hand_block = layout.hand_block

    for flag_index, start, conf_index in ((layout.left_flag, 0, -2),
                                          (layout.right_flag, hand_block, -1)):
        weights = np.where(batch[..., flag_index] > 0.5,
                           np.maximum(batch[..., conf_index], 1e-3), 0.0)

        block = batch[..., start:start + hand_block]
        total = np.zeros_like(weights)
        stacked = np.zeros_like(block)

        for shift in range(-half, half + 1):
            rolled_w = np.roll(weights, shift, axis=1)
            rolled_b = np.roll(block, shift, axis=1)
            # np.roll est circulaire : on annule ce qui a fait le tour.
            if shift > 0:
                rolled_w[:, :shift] = 0.0
            elif shift < 0:
                rolled_w[:, shift:] = 0.0
            total += rolled_w
            stacked += rolled_b * rolled_w[..., None]

        safe = total > 1e-6
        smoothed = np.where(safe[..., None], stacked / np.maximum(total, 1e-6)[..., None],
                            block)
        # Une main absente garde ses zeros.
        keep = (batch[..., flag_index] > 0.5)[..., None]
        out[..., start:start + hand_block] = np.where(keep, smoothed, block)

    return out


def drop_hand(batch, rng, layout, probability=0.3, max_span=12):
    """Efface une main sur un intervalle de frames, au hasard.

    En direct les mains disparaissent : couverture ~60% a seuil 0.7, et cinq
    desaccords mesures entre les clips et une vraie webcam (section 7.7). Le
    modele n a jamais ete entraine a cela. C est la seule des quatre pistes
    qui vise l ecart entrainement/direct plutot que la qualite des features.
    """
    out = batch.copy()
    hand_block = layout.hand_block
    length = out.shape[1]

    for sequence in range(len(out)):
        if rng.random() >= probability:
            continue
        side = rng.integers(2)
        flag_index = layout.left_flag if side == 0 else layout.right_flag
        start = 0 if side == 0 else hand_block
        conf_index = -2 if side == 0 else -1

        span = int(rng.integers(2, max_span + 1))
        begin = int(rng.integers(0, max(length - span, 1)))

        out[sequence, begin:begin + span, start:start + hand_block] = 0.0
        out[sequence, begin:begin + span, flag_index] = 0.0
        if layout.tail == 2:
            out[sequence, begin:begin + span, conf_index] = 0.0

    return out


def add_handshape(batch, layout=None, full=False):
    """Decrit la main autrement que par la flexion des doigts.

    Le repliement des 23 features derivees ne mesure QUE la flexion. Il ne
    dit rien de la position du pouce par rapport aux autres doigts, de
    l ecartement, ni de l ouverture globale — or ce sont des parametres de
    forme de main a part entiere en ASL, et c est ce qui separe les paires
    que la matrice de confusion a isolees.

    Pouvoir separateur mesure (AUC entre les deux classes d une paire, sur
    la moyenne par clip) avant d entrainer quoi que ce soit :

                        meilleur curl   meilleur candidat
      apple / candy          0.84            0.91   pouce-index
      bird / orange          0.89            0.98   paume-annul
      bed / mother           0.58            0.87   paume-auric
      thursday / shirt       0.86            0.99   pouce-auric
      apple / deaf           0.86            0.96   pouce-index

    bed / mother est le cas net : le repliement y est a 0.58, soit a peine
    mieux qu une piece lancee en l air.

    Tout est normalise par la largeur de paume, donc invariant a l echelle
    comme le repliement l est a la rotation.

      4 par main   pouce -> bout de chaque autre doigt (opposition)
      full ajoute :
      5 par main   bout -> poignet (main ouverte ou fermee)
      3 par main   ecart entre bouts adjacents
      1 par main   etendue des quatre bouts
    """
    layout = layout or Layout.from_dim(batch.shape[-1])
    step = layout.coords
    hand_block = layout.hand_block

    def point(off, index):
        start = off + index * step
        return batch[..., start:start + 2]

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    columns = []
    owners = []          # quelle main possede chaque colonne

    for side, off in enumerate((0, hand_block)):
        # La largeur de paume (base de l index -> base de l auriculaire)
        # s effondre a l ecran quand la paume se met de profil, et vaut 0
        # quand RTMPose replie une main invisible sur un seul point. Avec le
        # seul plancher de 1e-6, les rapports montaient a 900 000 dans 1.9%
        # des frames filtrees d ASL Citizen et 27.6% des frames brutes : le
        # pre-entrainement n apprenait plus rien. La longueur poignet ->
        # base du majeur, elle, reste visible de profil ; sa moitie sert de
        # largeur minimale (une paume de face fait ~0.7 fois cette longueur,
        # donc une main de face garde exactement ses valeurs). Le plancher
        # absolu, 10% d une paume mediane, couvre la main repliee.
        palm = np.maximum.reduce([dist(point(off, 5), point(off, 17)),
                                  0.5 * dist(point(off, 0), point(off, 9)),
                                  np.full(batch.shape[:-1], 0.02, dtype=batch.dtype)])

        # opposition du pouce : la position du pouce face aux autres doigts
        for tip in (8, 12, 16, 20):
            columns.append(dist(point(off, 4), point(off, tip)) / palm)
            owners.append(side)

        if full:
            for tip in (4, 8, 12, 16, 20):
                columns.append(dist(point(off, tip), point(off, 0)) / palm)
                owners.append(side)
            for a, b in ((8, 12), (12, 16), (16, 20)):
                columns.append(dist(point(off, a), point(off, b)) / palm)
                owners.append(side)
            tips = [point(off, t) for t in (4, 8, 12, 16, 20)]
            stacked = np.stack(tips, axis=-2)
            extent = np.linalg.norm(stacked.max(axis=-2) - stacked.min(axis=-2), axis=-1)
            columns.append(extent / palm)
            owners.append(side)

    extra = np.stack(columns, axis=-1).astype(np.float32)

    # Une main absente ne doit pas produire de valeurs inventees : ses
    # colonnes repassent a zero, les drapeaux disant deja qu il n y a rien.
    present = (batch[..., layout.left_flag] > 0.5,
               batch[..., layout.right_flag] > 0.5)
    for index, side in enumerate(owners):
        extra[..., index] *= present[side]

    return np.concatenate([batch, extra], axis=-1)


def add_symmetry(batch, layout=None):
    """Deux scalaires sur le rapport entre les deux mains.

    Beaucoup de signes bimanuels sont symetriques : les deux mains y prennent
    la meme configuration, en miroir l une de l autre. Le GRU peut en principe
    le deduire des coordonnees, et notre regle dit que ce genre de
    re-derivation ne rapporte rien (les vitesses et le proxy de profondeur
    seuls n ont rien donne, alors que le repliement, invariant a la rotation,
    a rapporte). C est donc un test de cette regle autant qu une feature.

      1  symetrie de position : ecart entre la main gauche et la DROITE
         reflechie par rapport a l axe du corps. L origine etant le milieu
         des epaules, l axe est x = 0.
      1  symetrie de configuration : ecart moyen des repliements doigt a doigt
    """
    layout = layout or Layout.from_dim(batch.shape[-1])
    step = layout.coords
    hand_block = layout.hand_block

    def point(off, index):
        start = off + index * step
        return batch[..., start:start + 2]

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    left_present = batch[..., layout.left_flag] > 0.5
    right_present = batch[..., layout.right_flag] > 0.5
    both = (left_present & right_present).astype(np.float32)

    # Position : la main droite reflechie doit se superposer a la gauche.
    gaps = []
    for index in range(HAND_POINTS):
        left = point(0, index)
        right = point(hand_block, index)
        reflected = np.stack([-right[..., 0], right[..., 1]], axis=-1)
        gaps.append(dist(left, reflected))
    position = np.mean(np.stack(gaps, axis=-1), axis=-1)

    # Configuration : meme repliement des deux cotes ?
    differences = []
    for base, chain in FINGERS:
        curls = []
        for off in (0, hand_block):
            straight = dist(point(off, chain[0]), point(off, chain[-1]))
            along = sum(dist(point(off, chain[i]), point(off, chain[i + 1]))
                        for i in range(len(chain) - 1))
            curls.append(straight / np.maximum(along, 1e-6))
        differences.append(np.abs(curls[0] - curls[1]))
    handshape = np.mean(np.stack(differences, axis=-1), axis=-1)

    # Les deux grandeurs n ont de sens qu avec DEUX mains.
    extra = np.stack([position * both, handshape * both], axis=-1).astype(np.float32)

    return np.concatenate([batch, extra], axis=-1)


def add_face_features(batch, layout):
    """20 distances bouts de doigts - visage (--face), en largeurs d epaules.

    Pouce et index de chaque main, vers le menton, la bouche, le nez, l entre-
    deux-yeux et les sourcils (FACE_TARGETS). A 1000 signes, la moitie des
    erreurs sont entre signes qui ne different que par de tels details
    d emplacement. Zero quand la main est absente, comme ses coordonnees.
    """
    step = layout.coords

    def point(index):
        start = layout.pose_start + index * step
        return batch[..., start:start + 2]

    targets = [np.mean([point(POSE_POINTS_BASE + FACE_SUBSET.index(k)) for k in group],
                       axis=0) for group in FACE_TARGETS]
    columns = []
    for offset, flag in ((0, layout.left_flag), (layout.hand_block, layout.right_flag)):
        present = batch[..., flag] > 0.5
        for tip in (4, 8):                                  # pouce, index
            start = offset + tip * step
            finger = batch[..., start:start + 2]
            for target in targets:
                columns.append(np.where(present, np.linalg.norm(finger - target, axis=-1), 0.0))
    return np.stack(columns, axis=-1).astype(np.float32)


def add_rich_features(batch, layout=None):
    """Rend explicites les parametres linguistiques de l ASL.

    Un signe se decrit par quatre parametres : configuration de la main,
    emplacement, orientation et mouvement. Les coordonnees brutes portent
    bien le mouvement (le GRU le lit dans la sequence) mais laissent les
    trois autres implicites. Avec ~11 clips par classe, le modele n a pas
    de quoi les redecouvrir seul.

    Tout est derive de x,y, que MediaPipe estime correctement — jamais de
    z, dont le retrait vaut +7.8 points.

      4   profondeur  : largeur de paume, longueur d avant-bras
     10   configuration : repliement de chaque doigt
      4   emplacement : distance main-nez et main-buste
      1   structure   : distance entre les deux mains
      4   orientation : angle poignet -> majeur, en sin/cos
     ---
     23 scalaires
    """
    layout = layout or Layout.from_dim(batch.shape[-1])
    step = layout.coords
    hand_block = layout.hand_block
    pose_start = layout.pose_start

    def point(off, index):
        start = off + index * step
        return batch[..., start:start + 2]       # toujours x,y

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)

    left_present = batch[..., layout.left_flag] > 0.5
    right_present = batch[..., layout.right_flag] > 0.5

    columns = []

    # --- profondeur : segments rigides, raccourcis par la perspective ----
    for off in (0, hand_block):
        columns.append(dist(point(off, 5), point(off, 17)))      # paume
    columns.append(dist(point(pose_start, 3), point(pose_start, 5)))   # avant-bras G
    columns.append(dist(point(pose_start, 4), point(pose_start, 6)))   # avant-bras D

    # --- configuration : repliement, invariant a la rotation ------------
    # bout-a-base divise par la longueur deployee du doigt : 1 = tendu,
    # ~0.3 = replie. Contrairement aux coordonnees brutes, cette mesure ne
    # change pas quand la main pivote.
    for off in (0, hand_block):
        for base, chain in FINGERS:
            straight = dist(point(off, chain[0]), point(off, chain[-1]))
            along = sum(dist(point(off, chain[i]), point(off, chain[i + 1]))
                        for i in range(len(chain) - 1))
            columns.append(straight / np.maximum(along, 1e-6))

    # --- emplacement : ou la main se trouve par rapport au corps ---------
    # L origine etant le milieu des epaules, |poignet| est deja la distance
    # au buste.
    nose = point(pose_start, POSE_NOSE)
    for off in (0, hand_block):
        wrist = point(off, 0)
        columns.append(dist(wrist, nose))
        columns.append(np.linalg.norm(wrist, axis=-1))

    # --- structure : mains jointes, ecartees, croisees -------------------
    columns.append(dist(point(0, 0), point(hand_block, 0)))

    # --- orientation : direction poignet -> articulation du majeur -------
    # En sin/cos pour eviter la discontinuite a +-180 degres.
    for off in (0, hand_block):
        vector = point(off, 9) - point(off, 0)
        norm = np.maximum(np.linalg.norm(vector, axis=-1), 1e-6)
        columns.append(vector[..., 0] / norm)
        columns.append(vector[..., 1] / norm)

    extra = np.stack(columns, axis=-1).astype(np.float32)

    # Une main absente ne doit pas produire de valeurs inventees : ses
    # colonnes sont remises a zero, les drapeaux de presence disant deja
    # au modele qu il n y a rien a lire.
    #       0-1 paumes, 2-3 avant-bras, 4-13 doigts, 14-17 emplacement,
    #       18 inter-mains, 19-22 orientation
    left_cols = [0, 4, 5, 6, 7, 8, 14, 15, 19, 20]
    right_cols = [1, 9, 10, 11, 12, 13, 16, 17, 21, 22]

    extra[..., left_cols] *= left_present[..., None]
    extra[..., right_cols] *= right_present[..., None]
    extra[..., 18] *= (left_present & right_present)[..., None][..., 0]

    return np.concatenate([batch, extra], axis=-1)


# ---------------------------------------------------------------- squelette
# Le graphe que lit le ST-GCN : 51 articulations. Les 21 points de chaque main
# dans l ordre COCO-WholeBody (0 poignet ; pouce 1-4 ; index 5-8 ; majeur
# 9-12 ; annulaire 13-16 ; auriculaire 17-20), main gauche puis droite, puis
# les 9 points de pose dans l ordre de la disposition brute : nez, epaules,
# coudes, poignets, hanches (gauche puis droite a chaque fois).
@keras.saving.register_keras_serializable(package="signify")
class Columns(layers.Layer):
    """Colonnes [start, end) du vecteur par frame : sans Lambda, que Keras 3
    refuse de recharger par defaut."""

    def __init__(self, start, end, **kwargs):
        super().__init__(**kwargs)
        self.start, self.end = int(start), int(end)

    def call(self, inputs):
        return inputs[..., self.start:self.end]

    def get_config(self):
        return {**super().get_config(), "start": self.start, "end": self.end}


@keras.saving.register_keras_serializable(package="signify")
class AttentionPool(layers.Layer):
    """Moyenne PONDEREE des frames, les poids appris.

    Le GRU lisait sa reponse dans son etat final, donc au bord de la fenetre,
    apres ~18 frames de repos : a l initialisation il oublie environ la
    moitie de sa memoire a chaque frame, et sur ASL Citizen il ne sortait
    jamais du hasard sur l echafaudage de 400 signes. La moyenne simple
    regle cela mais compte le repos autant que le signe. Ici un petit reseau
    note chaque frame (v . tanh(W h + b)), un softmax sur le temps en fait
    des poids qui somment a 1, et les frames masquees n en recoivent aucun.
    """

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.supports_masking = True

    def build(self, input_shape):
        self.kernel = self.add_weight(name="kernel", shape=(input_shape[-1], self.units),
                                      initializer="glorot_uniform")
        self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")
        self.score = self.add_weight(name="score", shape=(self.units, 1),
                                     initializer="glorot_uniform")

    def call(self, inputs, mask=None):
        hidden = tf.tanh(tf.einsum("btd,du->btu", inputs, self.kernel) + self.bias)
        scores = tf.einsum("btu,uo->bto", hidden, self.score)[..., 0]
        if mask is not None:
            scores = tf.where(mask, scores, tf.fill(tf.shape(scores), -1e9))
        weights = tf.nn.softmax(scores, axis=1)
        return tf.einsum("bt,btd->bd", weights, inputs)

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        return {**super().get_config(), "units": self.units}


def _classifier(x, num_classes):
    """La tete commune aux trois architectures : memes couches que le GRU,
    la couche de sortie EN DERNIER, puisque le transfert du pre-entrainement
    copie toutes les couches sauf la derniere, dans l ordre."""
    x = layers.Dense(128, activation="relu", name="head")(x)
    x = layers.Dropout(0.5, name="head_dropout")(x)
    return layers.Dense(num_classes, activation="softmax", name="output")(x)


def build_tcn(num_classes, units, feature_dim, project, readout="mean",
              norm="none", kernel=3, spatial_dropout=False, dropout_end=False):
    """Convolutions temporelles dilatees, NON causales.

    Le TCN de la litterature est causal (il ne voit que le passe) parce
    qu il est pense pour le flux continu. On classe une fenetre complete :
    comme notre GRU bidirectionnel, il voit avant et apres. Dilatations
    1, 2, 4, 8, 16 et deux convolutions de noyau 3 par bloc : champ
    recepteur de 125 frames, la fenetre entiere (80).

    Pas de Masking : avec la fenetre centree sur le signe (timebase), les
    bords sont des frames repetees, jamais des zeros.

    Mis a l essai apres le premier k-fold (0.8627, a egalite avec le GRU),
    chacun seul, comme le GRU avant lui. Par defaut, le modele d avant a
    l identique (memes couches, memes noms, memes tirages) :
    - readout "attention" : AttentionPool au lieu de la moyenne. ~36 des 80
      frames sont du repos ; c est ce qui a debloque le GRU ;
    - norm "batch" : BatchNormalization apres chaque convolution, avant le
      ReLU, comme le TCN standard et notre ST-GCN. Rien a voir avec la
      LayerNorm qui a fait perdre le GRU : elle remettait a l echelle les
      frames d entree, celle-ci stabilise les couches internes ;
    - kernel : noyau 5 ou 7 au lieu de 3, des transitions plus fines des le
      premier bloc ;
    - spatial_dropout : des canaux entiers retires (SpatialDropout1D) plutot
      que des valeurs isolees, que les frames voisines, presque identiques,
      rendent inoffensives ;
    - dropout_end : un seul dropout, apres le dernier bloc, au lieu d un par
      convolution. Avec norm "batch", chaque dropout d un bloc nourrit la
      BatchNorm suivante, qui apprend alors l echelle bruitee de
      l entrainement et l applique au test, ou le dropout est coupe (Li et
      al., CVPR 2019, "variance shift"). Apres le dernier bloc, plus aucune
      BatchNorm ne le suit.
    """
    inputs = layers.Input(shape=(MAX_LEN, feature_dim))
    x = inputs
    if project:
        x = layers.Dense(project, activation=None, name="projection")(x)
    dropout = layers.SpatialDropout1D if spatial_dropout else layers.Dropout

    def conv(x, i, part, dilation):
        x = layers.Conv1D(units, kernel, dilation_rate=dilation, padding="same",
                          activation=None if norm == "batch" else "relu",
                          name=f"tcn{i}_{part}")(x)
        if norm == "batch":
            x = layers.BatchNormalization(name=f"tcn{i}_{part}_bn")(x)
            x = layers.ReLU(name=f"tcn{i}_{part}_relu")(x)
        if dropout_end:
            return x
        return dropout(0.2, name=f"tcn{i}_drop_{part}")(x)

    for i, dilation in enumerate((1, 2, 4, 8, 16)):
        residual = x
        y = conv(conv(x, i, "a", dilation), i, "b", dilation)
        if residual.shape[-1] != units:
            residual = layers.Conv1D(units, 1, name=f"tcn{i}_res")(residual)
        x = layers.ReLU(name=f"tcn{i}_out")(layers.Add(name=f"tcn{i}_add")([y, residual]))
    if dropout_end:
        x = dropout(0.2, name="tcn_drop_end")(x)
    if readout == "attention":
        x = AttentionPool(name="attention")(x)
    else:
        x = layers.GlobalAveragePooling1D(name="pool")(x)
    return models.Model(inputs, _classifier(x, num_classes), name="tcn")


def build_stgcn(num_classes, feature_dim, raw_dim, gcn=None):
    """ST-GCN reconstruit pour 1000 signes : le tronc est dans stgcn.py.

    Par frame, le tronc rend la moyenne de ses points apres les blocs
    graphe-puis-temps. Les colonnes derivees (scalaires riches, forme de la
    main, distances au visage) passent par un petit flux temporel ramene a
    la meme cadence, et les deux sont joints AVANT l attention : elle choisit
    les frames du signe sur les deux a la fois. Puis la tete commune.
    """
    if raw_dim is None:
        raise ValueError("stgcn a besoin de raw_dim, le nombre de colonnes brutes")
    gcn = dict(gcn or {})
    derived_stream = gcn.pop("derived", True)
    inputs = layers.Input(shape=(MAX_LEN, feature_dim))
    x = stgcn_trunk(inputs, raw_dim, **gcn)
    if derived_stream and feature_dim > raw_dim:
        reduction = MAX_LEN // int(x.shape[1])
        derived = Columns(raw_dim, feature_dim, name="derived")(inputs)
        derived = layers.Conv1D(64, 9, padding="same", name="derived_conv")(derived)
        derived = layers.BatchNormalization(name="derived_bn")(derived)
        derived = layers.ReLU(name="derived_relu")(derived)
        if reduction > 1:
            derived = layers.AveragePooling1D(reduction, name="derived_pool")(derived)
        x = layers.Concatenate(name="merge")([x, derived])
    x = AttentionPool(name="attention")(x)
    return models.Model(inputs, _classifier(x, num_classes), name="stgcn")


def build_model(num_classes, units=96, feature_dim=155, cell="gru",
                label_smoothing=0.0, project=0, raw_dim=None, readout="last",
                clipnorm=None, layer_norm=False, tcn_norm="none", tcn_kernel=3,
                tcn_spatial_dropout=False, tcn_dropout_end=False, gcn=None):
    """cell : 'gru', 'lstm', 'stack' (une couche de chaque), 'tcn' ou 'stgcn'.

    readout, pour les cellules recurrentes : 'last' lit l etat final (WLASL),
    'mean' la moyenne des frames, 'attention' une moyenne aux poids appris
    (AttentionPool). TCN et ST-GCN font deja une moyenne sur le temps.

    Le fold 5 de la premiere baseline ASL Citizen s est effondre des le
    debut du pre-entrainement : GRU sature (meme sortie pour tous les clips,
    ecart 0.004 contre 0.78 au fold 1) et 0% des ReLU de la tete encore
    actives, donc plus aucun gradient et une prediction constante pour
    toujours. clipnorm (plafond de la norme du gradient) n y change rien,
    teste a 1.0 : avec Adam, la taille d un pas ne depend presque pas de
    celle du gradient. layer_norm s attaque a la cause, voir plus bas.

    GRU et LSTM resolvent le meme probleme (gradients qui s'evanouissent dans
    un RNN) et ne different que par la presence d'un etat de cellule separe.
    Les empiler n'ajoute donc pas d'information : c'est teste ici pour le
    verifier, pas parce qu'on l'attend.
    """
    loss = sign_loss(label_smoothing, num_classes)
    if cell in ("tcn", "stgcn"):
        model = (build_tcn(num_classes, units, feature_dim, project, readout=readout,
                           norm=tcn_norm, kernel=tcn_kernel,
                           spatial_dropout=tcn_spatial_dropout,
                           dropout_end=tcn_dropout_end)
                 if cell == "tcn"
                 else build_stgcn(num_classes, feature_dim, raw_dim, gcn))
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=clipnorm),
                      loss=loss, metrics=["accuracy"])
        return model

    # Sur GPU, cuDNN calcule le GRU entier en un appel, mais n accepte qu un
    # masque qui cache la FIN des sequences. Une frame nulle au milieu d un
    # clip le fait planter (il ne calcule pas autre chose). ASL Citizen n en a
    # aucune, ni l augmentation depuis qu elle n en fabrique plus : le masque
    # ne cache rien et cuDNN l accepte. use_cudnn=False aurait tout ralenti
    # 25x (98 s par epoch au lieu de 4), et Keras ne le sauvegarde pas.
    rnn = dict(dropout=0.3)
    pooled = readout != "last"
    if cell == "lstm":
        first = layers.LSTM(units, return_sequences=True, **rnn)
        second = layers.LSTM(units, return_sequences=pooled, **rnn)
    elif cell == "stack":
        first = layers.GRU(units, return_sequences=True, **rnn)
        second = layers.LSTM(units, return_sequences=pooled, **rnn)
    else:
        first = layers.GRU(units, return_sequences=True, **rnn)
        second = layers.GRU(units, return_sequences=pooled, **rnn)

    body = [
        layers.Input(shape=(MAX_LEN, feature_dim)),
        # Les frames de remplissage sont entierement nulles ; une vraie frame
        # ne l'est jamais (la pose est detectee dans 97% des frames au moins).
        layers.Masking(mask_value=0.0),
    ]

    if project:
        # Une dimension d entree qui entre DIRECTEMENT dans un GRU
        # bidirectionnel coute 3 x unites x 2 parametres, soit 576 a 96
        # unites, pour 580 clips d entrainement par fold. Avec une projection
        # elle n en coute plus que `project`.
        #
        # Sans activation, volontairement : une projection lineaire isole
        # l effet d economie de parametres, alors qu un ReLU y melerait un
        # gain de non-linearite. Et ce qu on cherche a distinguer, ce sont de
        # petits ecarts de distance entre doigts, qu un ReLU pourrait annuler.
        #
        # Le masque doit traverser : les frames de remplissage valent zero,
        # mais une couche Dense rend son biais pour une entree nulle, donc
        # sans propagation du masque le GRU lirait du remplissage non nul.
        body.append(layers.TimeDistributed(
            layers.Dense(project, activation=None), name="projection"))

    if layer_norm:
        # Les 155 colonnes ne sont pas a la meme echelle (ecart-type de 0.008
        # a 1.25 selon la colonne). Au fold 5 de la premiere baseline ASL
        # Citizen, la projection sortait des valeurs 2.5x plus grandes qu au
        # fold 1, le GRU s est sature (62% des sorties a +-1, 0.005 d ecart
        # entre clips) et n a plus jamais lu son entree. Remise a l echelle a
        # chaque frame, avant le GRU ; dans le modele, donc la demo suit.
        body.append(layers.LayerNormalization(name="input_norm"))

    body += [layers.Bidirectional(first), layers.Bidirectional(second)]
    if readout == "mean":
        body.append(layers.GlobalAveragePooling1D(name="pool"))
    elif readout == "attention":
        body.append(AttentionPool(name="attention"))
    elif readout != "last":
        raise ValueError(f"readout inconnu : {readout}")

    body += [
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ]

    model = models.Sequential(body)

    # sparse_categorical_crossentropy ne gere pas le lissage ; avec lissage
    # on passe donc par des labels one-hot.
    loss = sign_loss(label_smoothing, num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=clipnorm),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def signer_folds(records, k, seed=0):
    """Repartit les SIGNEURS en k groupes de taille (en clips) comparable."""
    counts = collections.Counter(r["signer_id"] for r in records)

    # Glouton : le signeur le plus gros va au groupe le plus leger.
    folds = [[] for _ in range(k)]
    loads = [0] * k

    for signer, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        target = loads.index(min(loads))
        folds[target].append(signer)
        loads[target] += count

    return [set(f) for f in folds], loads


# Le code dont depend un pre-entrainement. Si l une de ces definitions change
# (une augmentation corrigee, un modele retouche), un pre-entrainement mis en
# cache n est plus celui que le code produirait. Le corps de main() n est pas
# couvert : il change a chaque nouvelle option d affinage.
PRETRAIN_CODE = (Layout, load_sequences, top_glosses, signer_folds, pad_sequence,
                 mirror, time_warp, augment_batch, drop_hand, add_velocity,
                 real_lengths, warp_all, drop_frames_all, augment_batch_fast,
                 drop_z_indices, add_depth_proxy, gate_hands, add_handshape,
                 add_symmetry, add_rich_features, Columns, AttentionPool, _classifier,
                 build_tcn, build_stgcn, build_model, timebase, add_face_features, stgcn)

# Options qui n agissent qu APRES le pre-entrainement : les changer reprend le
# cache. Toute autre option le rend perime, y compris celles qui ne changent
# que la partition des signeurs (--vocab, --clips-from...), puisque c est elle
# qui decide quels signeurs le pre-entrainement exclut.
FINE_TUNE_ONLY = {"bn_recalibration", "no_load_cache", "prep_threads", "epochs", "tta", "tag", "only_fold", "seeds", "shared_pretrain",
                  "pretrain_cache", "interpolate", "smooth", "max_train_signers",
                  # change la vitesse, pas les nombres (verifie au bit pres)
                  "no_prefetch",
                  # le poids des tetes phonologiques n agit qu a l affinage,
                  # sauf avec --phonology-pretrain (voir pretrain_fingerprint)
                  "phonology",
                  # les specialistes partent du modele DEJA affine
                  "pair_specialists", "pair_epochs", "pair_lr",
                  # ce qui est ecrit des resultats, pas ce qui est appris
                  "oof_top_k", "memory_trace", "stream_fit", "cache_eval",
                  # le taux de l affinage, pas celui du pre-entrainement
                  "lr_schedule", "lr_floor", "lr_cycles", "lr_cycle_start",
                  "batch_scaling", "scale_from", "head_units", "head_dropout",
                  # une mesure de plus, rien d appris
                  "snapshots"}
# Le filtrage des mains ne touche l echafaudage qu avec --gate-pretrain.
GATE_OPTIONS = {"gate", "gate_soft", "gate_inside", "gate_conflict"}


def pretrain_fingerprint(args, device):
    """Ce qui determine un pre-entrainement : options, code et materiel.

    Le materiel compte : le GPU ne calcule pas les memes nombres que le CPU,
    et un cache GPU repris sur CPU ne reproduirait plus le run.
    """
    ignored = FINE_TUNE_ONLY | (set() if args.gate_pretrain else GATE_OPTIONS)
    options = {k: v for k, v in sorted(vars(args).items()) if k not in ignored}
    code = list(PRETRAIN_CODE)
    if args.phonology_pretrain:
        # Les tetes phonologiques entrent alors dans le pre-entrainement : leur
        # code et leur poids dans la perte en font partie. Sans elles, ni l un
        # ni l autre ne compte, et le cache d avant leur ajout reste valable.
        code += [add_phonology_heads, masked_sparse_crossentropy]
        options["phonology"] = args.phonology
    source = "".join(inspect.getsource(item) for item in code)
    return {"options": options, "device": device,
            "code": hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]}


def load_pretrain(path, fingerprint, defaults=None):
    """Le pre-entrainement en cache, None s il n existe pas, arret s il est perime.

    defaults : les valeurs par defaut des options. Une option ajoutee apres la
    creation du cache n y figure pas ; laissee a sa valeur par defaut, elle ne
    change rien au pre-entrainement et ne doit pas le rendre perime.
    """
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        cached = pickle.load(handle)
    old = cached["fingerprint"]
    defaults = defaults or {}

    def same(key):
        mine, theirs = fingerprint["options"], old["options"]
        if key in mine and key in theirs:
            return mine[key] == theirs[key]
        present = mine if key in mine else theirs
        return key in defaults and present[key] == defaults[key]

    stale = sorted(k for k in set(old["options"]) | set(fingerprint["options"])
                   if not same(k))
    stale += [k for k in ("device", "code") if old[k] != fingerprint[k]]
    if stale:
        raise SystemExit(
            f"{path} vient d un autre pre-entrainement (differe : "
            f"{', '.join(stale)}). Le reprendre melangerait deux configurations "
            f"sans le dire : choisir un autre dossier --pretrain-cache.")
    return cached


def save_pretrain(path, entry):
    # Ecriture atomique, comme l extraction : un run interrompu ne laisse pas
    # un fichier tronque que le suivant prendrait pour un cache valide.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = path + ".tmp"
    with open(partial, "wb") as handle:
        pickle.dump(entry, handle)
    os.replace(partial, path)


# Les composantes phonologiques d ASL-LEX que le modele apprend a predire en
# plus du signe (--phonology). Remplies pour les 400 premiers rangs ; seules
# la flexion (32 sur 400) et le mouvement (72) ont des trous, que la perte
# ignore. "None" n est pas un trou : c est un signe sans deplacement.
PHONOLOGY = ("Handshape.2.0", "SelectedFingers.2.0", "Flexion.2.0",
             "MajorLocation.2.0", "Movement.2.0", "SignType.2.0")
# --phonology-set fine : les composantes plus fines d ASL-LEX, toutes visibles.
# A 1000 signes, 52 % des erreurs sont entre deux signes qui partagent au
# moins 5 des 7 traits de base : ce qui les separe est la (emplacement precis
# et de fin, contact, main non dominante, pouce, repetition, changements de
# la main). Les colonnes lexicales (initialisation, emprunt, composition,
# densite de voisinage) ne se voient pas et restent dehors.
PHONOLOGY_FINE = PHONOLOGY + (
    "MinorLocation.2.0", "SecondMinorLocation.2.0", "Contact.2.0",
    "NonDominantHandshape.2.0", "ThumbPosition.2.0", "ThumbContact.2.0",
    "RepeatedMovement.2.0", "FlexionChange.2.0", "Spread.2.0",
    "SpreadChange.2.0", "UlnarRotation.2.0")
PHONOLOGY_SETS = {"base": PHONOLOGY, "fine": PHONOLOGY_FINE}
ASL_LEX_PATH = os.path.join(PROJECT_ROOT, "data", "asl_lex", "signdata.csv")


def phonology_table(features_dir, components=PHONOLOGY):
    """glose -> valeur de chaque composante (None si ASL-LEX ne la donne pas).

    Le code ASL-LEX de chaque glose vient de ranked_signs.json, a cote du
    dossier de features : c est lui qui a choisi le vocabulaire.
    """
    ranked = os.path.join(os.path.dirname(os.path.normpath(features_dir)),
                          "ranked_signs.json")
    with open(ranked, encoding="utf-8") as handle:
        codes = {s["gloss"]: s["code"] for s in json.load(handle)}
    # signdata.csv n est pas en UTF-8 valide partout ; latin-1 lit tout.
    with open(ASL_LEX_PATH, encoding="latin-1") as handle:
        lex = {row["Code"]: row for row in csv.DictReader(handle)}
    def value(row, column):
        text = (row.get(column) or "").strip()
        return None if text in ("", "NA") else text

    return {gloss: tuple(value(lex[code], c) for c in components)
            for gloss, code in codes.items() if code in lex}


# --smoothing-twins : une part du lissage va aux jumeaux du signe au lieu
# d etre etalee sur tout le vocabulaire (NLA-SLR, Zuo et al. CVPR 2023, en
# plus simple : une part fixe pour des jumeaux connus, pas une similarite de
# mots). Jumeaux : variante numerotee de la meme glose (FINE1/FINE2) ou meme
# entree Signbank dans ASL-LEX (SPECIAL1/UNIQUE) ; 172 des 1000 signes en ont,
# et 31 % des erreurs du fold 1 vont a l un d eux. Le partage par mots
# anglais d ASL-LEX a ete ecarte : trop large (BIRD aurait 29 jumeaux, dont
# BREAD). Pose par main() avant la construction des modeles ; None = le
# lissage habituel de Keras.
TWIN_TARGETS = None


def twin_groups(features_dir, glosses):
    """Pour chaque glose, dans l ordre des classes, les indices de ses jumeaux."""
    ranked = os.path.join(os.path.dirname(os.path.normpath(features_dir)),
                          "ranked_signs.json")
    with open(ranked, encoding="utf-8") as handle:
        codes = {s["gloss"]: s["code"] for s in json.load(handle)}
    with open(ASL_LEX_PATH, encoding="latin-1") as handle:
        lex = {row["Code"]: row for row in csv.DictReader(handle)}

    def lemma(gloss):
        return (lex.get(codes.get(gloss), {}).get("SignBankLemmaID") or "").strip()

    base = [g.rstrip("0123456789") for g in glosses]
    lemmas = [lemma(g) for g in glosses]
    return [[j for j in range(len(glosses))
             if j != i and (base[j] == base[i] or (lemmas[i] and lemmas[j] == lemmas[i]))]
            for i in range(len(glosses))]


def twin_targets(groups, smoothing, share):
    """(C, C) float32 : la cible de chaque classe, lignes de somme 1.

    Sans jumeau, exactement le lissage de Keras : 1 - e + e/C sur la vraie
    classe, e/C partout ailleurs. Avec jumeaux, la part `share` du lissage
    leur va a parts egales, le reste reste etale comme chez Keras.
    """
    size = len(groups)
    targets = np.full((size, size), smoothing / size, np.float32)
    for i, twins in enumerate(groups):
        if twins:
            targets[i] = smoothing * (1.0 - share) / size
            targets[i, twins] += smoothing * share / len(twins)
        targets[i, i] += 1.0 - smoothing
    return targets


def set_twin_targets(targets):
    global TWIN_TARGETS
    TWIN_TARGETS = targets


class TargetCrossentropy(keras.losses.Loss):
    """Entropie croisee contre la ligne de `targets` de la vraie classe.

    y_true arrive en one-hot, comme pour le lissage de Keras (voir la
    preparation des lots). Pas d enregistrement : la table ferait 1 million
    de nombres dans la configuration, et le k-fold ne sauve pas ses modeles.
    """

    def __init__(self, targets, name="twin_smoothing", **kwargs):
        super().__init__(name=name, **kwargs)
        self.table = tf.constant(np.asarray(targets, np.float32))

    def call(self, y_true, y_pred):
        soft = tf.matmul(tf.cast(y_true, "float32"), self.table)
        return keras.losses.categorical_crossentropy(soft, tf.cast(y_pred, "float32"))


def sign_loss(label_smoothing, num_classes):
    """La perte du signe : clairsemee sans lissage, one-hot lissee sinon,
    lissee vers les jumeaux avec --smoothing-twins (table a la taille du
    vocabulaire cible ; --smoothing-twins refuse le pre-entrainement)."""
    if label_smoothing <= 0:
        return "sparse_categorical_crossentropy"
    if TWIN_TARGETS is not None and TWIN_TARGETS.shape[0] == num_classes:
        return TargetCrossentropy(TWIN_TARGETS)
    return tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)


def masked_sparse_crossentropy(y_true, y_pred):
    """Entropie croisee qui ignore les etiquettes -1 (composante inconnue)."""
    y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
    known = tf.cast(y_true >= 0, y_pred.dtype)
    loss = tf.keras.losses.sparse_categorical_crossentropy(tf.maximum(y_true, 0), y_pred)
    return loss * known


def bn_probes(model):
    """Chaque BatchNorm du modele, avec un modele qui rend son entree.

    Sert a remesurer les statistiques des BatchNorm SANS dropout (voir
    build_tcn, dropout_end) : un dropout place avant une BatchNorm lui fait
    apprendre l echelle bruitee de l entrainement, que le test, sans dropout,
    n a plus. Les modeles partagent les couches de `model` : ils suivent ses
    poids sans copie. Vide sans BatchNorm.
    """
    norms = [l for l in model.layers if isinstance(l, layers.BatchNormalization)]
    return [(layer, models.Model(model.inputs, layer.input)) for layer in norms]


def recalibrate_bn(probes, x, batch_size):
    """Remesure moyenne et variance de chaque BatchNorm sur x, dropout coupe.

    Couche par couche, dans l ordre : l entree de la n-ieme depend des
    precedentes, deja remesurees. Rend les statistiques d avant, pour
    restore_bn : l entrainement doit reprendre exactement ou il etait.
    """
    saved = [(layer.moving_mean.numpy(), layer.moving_variance.numpy())
             for layer, _ in probes]
    for layer, probe in probes:
        values = probe.predict(x, batch_size=batch_size, verbose=0)
        axes = tuple(range(values.ndim - 1))
        layer.moving_mean.assign(values.mean(axis=axes))
        layer.moving_variance.assign(values.var(axis=axes))
    return saved


def restore_bn(probes, saved):
    for (layer, _), (mean, variance) in zip(probes, saved):
        layer.moving_mean.assign(mean)
        layer.moving_variance.assign(variance)


def add_phonology_heads(model, sizes, weight, clipnorm=None, label_smoothing=0.0):
    """Le MEME modele, plus une tete par composante phonologique.

    Les tetes partent de ce que lit la couche dense de la tete du signe
    (sortie de l attention pour le GRU) : linaires, ~12 000 parametres pour
    les 6 composantes, +4 %. Le modele rendu PARTAGE ses couches avec
    `model` : l entrainer entraine `model`, qui predit toujours le seul signe,
    si bien que l evaluation, le transfert du pre-entrainement et la demo ne
    changent pas. build_model n est pas touche, et l empreinte du cache non
    plus.

    Les composantes apprennent de tous les signes qui les partagent (la main
    plate revient dans 13 des 100 cibles) ; c est ce qui doit aider le tronc
    a coder la forme de la main, la ou les paires confondues different.
    """
    trunk = model.layers[-3].input
    heads = [layers.Dense(size, activation="softmax", name=f"phonology_{i}")
             for i, size in enumerate(sizes)]
    trainer = models.Model(model.inputs, [model.outputs[0]] + [h(trunk) for h in heads])
    main_loss = sign_loss(label_smoothing, model.outputs[0].shape[-1])
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=clipnorm),
                    loss=[main_loss] + [masked_sparse_crossentropy] * len(sizes),
                    loss_weights=[1.0] + [weight] * len(sizes),
                    metrics=[["accuracy"]] + [[] for _ in sizes])
    return trainer, heads


def sign_accuracy(history):
    """La precision du signe dans un historique Keras, une ou plusieurs sorties."""
    if "accuracy" in history.history:
        return history.history["accuracy"][0]
    return next(v for k, v in history.history.items() if k.endswith("accuracy"))[0]


def stored_probabilities(probabilities, suffix="", top_k=0):
    """Les probabilites hors fold telles qu enregistrees dans le JSON.

    Par defaut TOUTES, comme toujours (avec --tta elles somment a 2 par clip).
    Gardees en tableau numpy jusqu a l ecriture du JSON (json_default) : en
    listes Python, 5 folds a 1000 signes occupaient ~1 Go de memoire de plus,
    pour un fichier identique.

    top_k (--oof-top-k) : seulement les top_k meilleures par clip,
    NORMALISEES (somme 1 sur toutes les classes), indices a part. A 1000
    signes, le fichier complet pese ~138 Mo par fold.
    """
    if not top_k:
        return {f"probabilities{suffix}": np.round(probabilities, 5)}
    normalised = probabilities / probabilities.sum(axis=1, keepdims=True)
    top = np.argsort(-normalised, axis=1)[:, :top_k]
    return {f"top_indices{suffix}": top.tolist(),
            f"top_probabilities{suffix}": np.round(
                np.take_along_axis(normalised, top, axis=1), 5).tolist(),
            "top_k": top_k}


def fine_tune_lr(base, epoch, epochs, floor=0.01, schedule="cosine", cycles=1,
                 cycle_start=0):
    """Taux d Adam a l epoch `epoch` (0 = la premiere) pendant l affinage.

    cosine : demi-cosinus de base a floor x base sur tout l affinage. Le taux
    constant (1e-3) laissait la courbe a 1000 signes monter encore de 0.2 a
    0.6 point toutes les 10 epochs a la fin des 120. Mesure au fold 1 : +0.9
    sur la precision d un modele seul, mais -1.6 sur la moyenne des 30
    dernieres epochs : le modele se pose, ses derniers etats se ressemblent,
    et leur moyenne n apporte plus rien.

    cyclic : taux constant jusqu a cycle_start, puis `cycles` demi-cosinus de
    base a floor x base, chacun repartant de base (Snapshot Ensembles, Huang
    et al. 2017). Chaque fin de cycle donne un instantane pose, et la remontee
    du taux l envoie ailleurs : les instantanes sont bons ET differents.
    """
    if schedule == "constant" or (schedule == "cyclic" and epoch < cycle_start):
        return base
    if schedule == "cyclic":
        length = (epochs - cycle_start) // cycles
        progress = ((epoch - cycle_start) % length) / max(length - 1, 1)
    else:
        progress = epoch / max(epochs - 1, 1)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * progress)))


def widen_head(model, units, dropout, label_smoothing=0.0, clipnorm=None):
    """Le meme tronc, avec une tete de classification reglable.

    _classifier (Dense 128 + dropout 0.5) a ete regle a 100 signes ; a 1000,
    toute la decision passe par 128 nombres avant de choisir entre 1000
    classes. La tete est reconstruite ici, apres build_model, plutot que dans
    build_model : son code fait partie de l empreinte du cache de
    pre-entrainement, et le toucher rendrait perimes les caches existants.
    Meme disposition (tete, dropout, sortie en dernier) : add_phonology_heads
    se branche toujours sur l entree de layers[-3].
    """
    trunk = model.layers[-3].input
    x = layers.Dense(units, activation="relu", name="head_wide")(trunk)
    x = layers.Dropout(dropout, name="head_wide_dropout")(x)
    output = layers.Dense(model.layers[-1].units, activation="softmax",
                          name="output_wide")(x)
    wide = models.Model(model.inputs, output)
    loss = sign_loss(label_smoothing, model.layers[-1].units)
    wide.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=clipnorm),
                 loss=loss, metrics=["accuracy"])
    return wide


def scale_adam(optimizer, k, mode="adam"):
    """Adapter Adam a un lot k fois plus grand que celui de la recette.

    lr : taux x racine(k). adam : regle de Malladi et al. (NeurIPS 2022,
    def. 5.2) : taux x racine(k), 1-beta1 et 1-beta2 x k, epsilon / racine(k).
    Au pre-entrainement (lot 128 contre 32), la courbe par epoch etait
    pratiquement la meme, et chaque epoch ~2.8x plus rapide.
    """
    optimizer.learning_rate = float(optimizer.learning_rate) * k ** 0.5
    if mode == "adam":
        optimizer.beta_1 = 1 - k * (1 - optimizer.beta_1)
        optimizer.beta_2 = 1 - k * (1 - optimizer.beta_2)
        optimizer.epsilon = optimizer.epsilon / k ** 0.5


def snapshot_epochs(total, count, schedule="constant", cycles=1, cycle_start=0):
    """Les epochs (1 = la premiere) des instantanes dont on mesure l ensemble.

    Avec un taux cyclique : la fin de chaque cycle. Sinon, la regle de
    train_final.snapshot_epochs, que le modele livre utilise : `count`
    epochs reparties sur les 30 dernieres, par position, jamais par score.
    """
    if schedule == "cyclic":
        # Les `count` DERNIERES fins de cycle (toutes si count vaut 0) : les
        # premiers cycles donnent des instantanes moins appris.
        length = (total - cycle_start) // cycles
        ends = [cycle_start + length * (i + 1) for i in range(cycles)]
        return ends[-count:] if count else ends
    if count <= 1:
        return [total]
    window = min(30, total)
    step = (window - 1) / (count - 1)
    return sorted({total - round(i * step) for i in range(count)})


def release_memory():
    """Rendre au systeme la memoire que Python et numpy ont liberee.

    Les sequences du cache sont ~30 000 petits tableaux : liberes, ils restent
    dans le tas de malloc, comptes dans la RSS (2.3 Go a 1000 signes avec le
    visage) et inutilisables pour les grands tableaux, qui passent par mmap.
    malloc_trim les rend. Sans effet hors Linux.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def memory_mb():
    """(RSS, pic depuis la derniere remise a zero, swap), en Mo. Linux seulement."""
    values = {}
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith(("VmRSS", "VmHWM", "VmSwap")):
                    key, value = line.split(":")
                    values[key] = int(value.split()[0]) // 1024
    except OSError:
        pass
    return values.get("VmRSS"), values.get("VmHWM"), values.get("VmSwap", 0)


def memory_mark(label, enabled=True):
    """--memory-trace : memoire a cette etape, et son PIC depuis la precedente.

    Le pic est remis a zero apres chaque mesure (/proc/self/clear_refs), si
    bien que chaque pic se rapporte a la phase qui vient de s ecouler. Ecrit
    quand le run a 1000 signes avec le visage est passe en swap (11 Go sur
    12), pour savoir ou va la memoire avant de la reduire.
    """
    if not enabled:
        return
    rss, peak, swapped = memory_mb()
    # En swap, la RSS ne compte plus ce qui est parti sur le disque.
    print(f"    [memoire] {label:44s} {rss:>6} Mo   pic {peak:>6} Mo"
          f"{f'   swap {swapped} Mo' if swapped else ''}", flush=True)
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
    except OSError:
        pass


class LazyInputs:
    """Entrees du modele calculees par morceaux, a chaque prediction.

    Les entrees de test et leur miroir etaient gardees en entier tout le fold
    (2 x 0.42 Go a 1000 signes avec le visage), et predict() en refaisait une
    copie a chaque appel. Recalculees par morceaux de 4096 clips, multiple du
    lot de 32 de predict : les lots sont les memes, les probabilites aussi
    (4096 : 6 appels a predict par jeu de test au lieu de 24 a 1024).
    """

    def __init__(self, raw, prepare, chunk=4096, cache=False):
        self.raw, self.prepare, self.chunk = raw, prepare, chunk
        # cache : les morceaux prepares une fois pour tout le fold. Le
        # recalcul a chaque epoch coutait ~3 s par epoch a 1000 signes avec le
        # visage ; garder les morceaux coute la taille des entrees (0.4 Go par
        # jeu), mais jamais un seul bloc ni la copie de predict() d avant.
        self.cached = ([prepare(raw[start:start + chunk])
                        for start in range(0, len(raw), chunk)] if cache else None)

    def __len__(self):
        return len(self.raw)

    def _chunks(self):
        if self.cached is not None:
            yield from self.cached
            return
        for start in range(0, len(self.raw), self.chunk):
            yield self.prepare(self.raw[start:start + self.chunk])

    def predict(self, model):
        return np.concatenate([model.predict(part, verbose=0) for part in self._chunks()])


class EpochChunks:
    """Une epoch preparee morceau par morceau, au fil de fit().

    --fast-prep prepare l epoch en PREP_CHUNKS morceaux, chacun avec sa
    graine. Tout preparer d avance gardait l epoch entiere en memoire (1.7 Go
    a 1000 signes avec le visage, le double avec le prechargement), alors que
    l affinage ne la lit plus que lot par lot (train_epoch). Ici chaque morceau
    est calcule quand le premier de ses lots est demande, `lookahead`
    morceaux d avance sur les fils de preparation, et oublie une fois passe :
    memes morceaux, memes graines, memes donnees, ~3 morceaux en memoire.
    """

    def __init__(self, sizes, build, pool, lookahead=4, kickoff=2):
        self.bounds = np.cumsum([0] + list(sizes))
        self.build, self.pool, self.lookahead = build, pool, lookahead
        self.futures = {}
        self.width = None
        self.waited = 0.0             # secondes passees a attendre un morceau
        # Les `kickoff` premiers morceaux sont lances des maintenant : l epoch
        # est preparee (prepared_epochs) pendant que la precedente s entraine,
        # et sans cela fit() attendait le premier morceau a chaque epoch (1.3
        # s). En lancer 4 supprimait l attente mais montait le pic de 1.3 Go
        # (8 morceaux en preparation a la fois) ; 2 en gardent l essentiel.
        for index in range(min(kickoff, len(sizes))):
            self.futures[index] = pool.submit(build, index)

    def __len__(self):
        return int(self.bounds[-1])

    def _chunk(self, index):
        for ahead in range(index, min(index + self.lookahead + 1, len(self.bounds) - 1)):
            if ahead not in self.futures:
                self.futures[ahead] = self.pool.submit(self.build, ahead)
        started = time.perf_counter()
        data = self.futures[index].result()
        self.waited += time.perf_counter() - started
        for passed in [k for k in self.futures if k < index]:
            del self.futures[passed]
        return data

    def __getitem__(self, key):
        start, stop = key.start or 0, min(key.stop, len(self))
        pieces = []
        index = int(np.searchsorted(self.bounds, start, side="right")) - 1
        while start < stop:
            data = self._chunk(index)
            low = start - self.bounds[index]
            high = min(stop, self.bounds[index + 1]) - self.bounds[index]
            pieces.append(data[low:high])
            start = self.bounds[index] + high
            index += 1
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


# Lots par appel de fit() dans train_epoch : 64 x 32 = 2048 clips, ~140 Mo
# convertis par appel a 1000 signes avec le visage. 256 lots (3 appels par
# epoch au lieu de 12) etaient plus lents : chaque tranche couvrant ~5
# morceaux d EpochChunks, fit() les attendait (5 s par epoch) et le pic
# montait de 2.8 Go.
SPAN_BATCHES = 64
# Mesure le 1er decembre sur le ST-GCN a 1000 signes (GPU a 79 % en moyenne,
# un arret de 0.2-0.5 s par appel de fit()) : enchainer 8 ou 32 lots par appel
# au GPU (compile(steps_per_execution)) ou allonger les tranches a 128 ou 256
# lots ne gagnait que 0 a 5.6 % par epoch, pour plusieurs minutes de
# compilation. Le GPU est occupe par les nombreuses petites operations du
# modele, pas par l aller-retour avec Python. Non retenu.


def train_epoch(trainer, x, y, batch_size, span=SPAN_BATCHES):
    """Une epoch d affinage, par tranches de `span` lots donnees a fit().

    fit() sur l epoch entiere la recopiait en un seul tenseur (1.7 Go par
    epoch a 1000 signes avec le visage) ; nourri par un PyDataset, il creait
    a chaque epoch un generateur TensorFlow qui gardait l epoch en memoire
    (2.6 Go de swap en 5 epochs) ; train_on_batch attendait le GPU a chaque
    lot (31 s par epoch au lieu de ~17). Par tranches, chaque conversion fait
    ~140 Mo et fit() enchaine les lots dans la tranche.

    x : un tableau ou un EpochChunks. La tranche est un multiple du lot : les
    lots sont ceux de l epoch, dans son ordre, deja melange par
    prepared_epochs (shuffle=False ; fit() la remelangeait en plus avant, d ou
    des resultats equivalents mais plus identiques au bit pres).

    Rend un historique au format de fit() : la precision du signe moyennee
    sur tous les clips de l epoch, ponderee par la taille des tranches.
    """
    step = batch_size * span
    correct, seen = 0.0, 0
    for start in range(0, len(x), step):
        part = slice(start, start + step)
        target = (tuple(t[part] for t in y) if isinstance(y, (list, tuple))
                  else y[part])
        inputs = x[part]
        history = trainer.fit(inputs, target, batch_size=batch_size, epochs=1,
                              shuffle=False, verbose=0)
        correct += float(sign_accuracy(history)) * len(inputs)
        seen += len(inputs)
    return types.SimpleNamespace(history={"accuracy": [correct / seen]})


class Rows:
    """Les lignes `index` d un tableau, sans les copier : rows[k] lit
    base[index[k]]. Le fold d entrainement etait une copie de ~24 500 clips
    (1.1 Go a 1000 signes avec le visage) ; avec elle le processus passait en
    swap et chaque epoch prenait 4x plus longtemps. Memes lignes, meme ordre,
    memes tirages : resultats identiques.
    """

    def __init__(self, base, index):
        self.base, self.index = base, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        return self.base[self.index[key]]

    @property
    def shape(self):
        return (len(self.index),) + self.base.shape[1:]


class EpochRecord:
    """Ce qu une passe d affinage garde de ses probabilites par epoch quand
    il n y a qu UNE graine, sans specialistes ni BatchNorm remesuree : la
    precision de chaque epoch, et la somme des probabilites sur la fenetre de
    fin. C est tout ce que la suite en tirait, et dans le meme ordre de
    calcul, donc les resultats sont identiques. Garder les matrices coutait
    clips x classes x 4 octets par epoch : 2.9 Go a 1000 signes et 120
    epochs, et WSL tuait le processus (11.4 Go sur 12).
    """

    def __init__(self, test_y, window, snapshots=()):
        self.test_y, self.window = test_y, window
        self.accuracy, self.window_sum = [], None
        # Epochs de la fenetre reellement evaluees (--eval-every) : la moyenne
        # des probabilites de fin se divise par elles, pas par 30.
        self.window_count = 0
        # Epochs (1 = la premiere) des instantanes : leurs probabilites sont
        # gardees, une matrice chacune, pour mesurer leur ensemble.
        self.snapshots, self.snapshot_sum = set(snapshots), None

    def append(self, probabilities):
        """None : epoch non evaluee (--eval-every), precision inconnue."""
        epoch = len(self.accuracy)
        if probabilities is None:
            self.accuracy.append(None)
            return
        self.accuracy.append(float((probabilities.argmax(axis=1) == self.test_y).mean()))
        if epoch in self.window:
            # 0 + ... : comme sum(), qui part de 0, dans l ancien calcul.
            self.window_sum = (0 + probabilities if self.window_sum is None
                               else self.window_sum + probabilities)
            self.window_count += 1
        if epoch + 1 in self.snapshots:
            self.snapshot_sum = (0 + probabilities if self.snapshot_sum is None
                                 else self.snapshot_sum + probabilities)

    def __len__(self):
        return len(self.accuracy)


def plateau_of(curve):
    """La moyenne des 30 dernieres epochs, sans celles que --eval-every n a
    pas evaluees (None)."""
    return float(np.mean([a for a in curve[-30:] if a is not None]))


def json_default(value):
    """Les tableaux numpy gardes en memoire, ecrits en listes au dernier moment."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} non serialisable")


# Clips vus par epoch d un specialiste : ~50 clips d entrainement par paire
# ne font que 2 lots, on les repete donc (chaque copie augmentee a part).
PAIR_EPOCH_CLIPS = 256


def build_pair_specialist(model, first, second, learning_rate=1e-4, clipnorm=None,
                          label_smoothing=0.0):
    """Une COPIE du modele affine qui ne choisit plus qu entre deux signes.

    Affiner le modele lui-meme sur deux signes lui ferait oublier les 98
    autres ; la copie a ses propres poids, le modele n est pas touche, et le
    specialiste ne sert que quand les deux premiers choix du modele sont
    exactement la paire (voir --pair-specialists).

    La sortie part des lignes `first` et `second` de celle du modele : au
    depart le specialiste rend exactement le choix du modele entre les deux
    (son softmax a 100 classes restreint a la paire). Tout ce qu il change
    ensuite vient des clips de la paire.

    BatchNorm figees (mode inference) : remesurer leurs statistiques sur
    ~50 clips de deux signes les deplacerait sans rien apprendre ; c est le
    reglage habituel pour affiner sur peu de donnees (guide Keras du
    transfert). jit_compile=False : 30 specialistes par run, chacun pour une
    poignee de lots ; XLA couterait plus a compiler qu il ne ferait gagner.
    """
    clone = tf.keras.models.clone_model(model)
    clone.set_weights(model.get_weights())
    for layer in clone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    output = layers.Dense(2, activation="softmax", name="pair_output")
    specialist = models.Model(clone.inputs, output(clone.layers[-1].input))
    kernel, bias = model.layers[-1].get_weights()
    output.set_weights([kernel[:, [first, second]], bias[[first, second]]])
    loss = (tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
            if label_smoothing > 0 else "sparse_categorical_crossentropy")
    specialist.compile(optimizer=tf.keras.optimizers.Adam(learning_rate, clipnorm=clipnorm),
                       loss=loss, metrics=["accuracy"], jit_compile=False)
    return specialist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--pretrain-batch", type=int, default=0, metavar="N",
                        help="taille de lot du pre-entrainement seulement (0 = "
                             "--batch). Le GPU attend entre les petits lots : 128 "
                             "va ~2.8x plus vite que 32 (mesure sur le TCN combine)")
    parser.add_argument("--bn-recalibration", action="store_true",
                        help="noter aussi chaque epoch avec les BatchNorm "
                             "remesurees sans dropout (bn_probes). Mesure faite sur "
                             "le TCN combine : +0.1 point, negligeable ; coute ~2 "
                             "evaluations de plus et 10 compilations par fold")
    parser.add_argument("--no-load-cache", action="store_true",
                        help="relire les fichiers de features au lieu du cache "
                             "de chargement (load_cache/ a cote du dossier)")
    parser.add_argument("--fast-prep", action="store_true",
                        help="preparer chaque epoch en 16 morceaux sur plusieurs "
                             "fils, augmentation sans boucle Python "
                             "(augment_batch_fast). Memes augmentations, autres "
                             "tirages : les resultats changent, pas leur loi")
    parser.add_argument("--prep-threads", type=int, default=8,
                        help="fils pour --fast-prep ; ne change que la vitesse")
    parser.add_argument("--pretrain-scaling", default="none",
                        choices=("none", "lr", "adam"),
                        help="adapter Adam au lot du pre-entrainement, k = "
                             "pretrain-batch / batch. lr : taux x racine(k). adam : "
                             "regle de Malladi et al. (NeurIPS 2022, def. 5.2), taux "
                             "x racine(k), 1-beta1 et 1-beta2 x k, epsilon / racine(k)")
    parser.add_argument("--units", type=int, default=96)
    parser.add_argument("--project", type=int, default=0, metavar="N",
                        help="projeter l entree sur N dimensions avant le GRU, "
                             "pour qu une feature coute N parametres au lieu de "
                             "3 x unites x 2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--velocity", action="store_true",
                        help="ajoute les deltas image-a-image (155 -> 310)")
    parser.add_argument("--tag", default="")
    parser.add_argument("--deterministic", action="store_true",
                        help="calcul reproductible au bit pres (GPU) ; sans "
                             "lui, --only-fold ne reproduit plus un fold "
                             "interrompu sur GPU")
    parser.add_argument("--cell", default="gru",
                        choices=("gru", "lstm", "stack", "tcn", "stgcn"),
                        help="tcn : convolutions dilatees non causales ; stgcn : "
                             "graphe sur les 51 articulations du squelette")
    parser.add_argument("--clipnorm", type=float, default=0.0, metavar="X",
                        help="plafond de la norme du gradient (0 = aucun). "
                             "N empeche PAS l effondrement du fold 5 de la "
                             "premiere baseline ASL Citizen (teste a 1.0)")
    parser.add_argument("--layer-norm", action="store_true",
                        help="LayerNormalization entre la projection et le GRU : "
                             "remet l entree a l echelle a chaque frame. Contre "
                             "l effondrement du fold 5, voir build_model.")
    parser.add_argument("--phonology", type=float, default=0.0, metavar="LAMBDA",
                        help="predire aussi les 6 composantes ASL-LEX du signe "
                             "(forme de main, doigts, flexion, emplacement, "
                             "mouvement, une/deux mains), avec ce poids dans la "
                             "perte. A l affinage seulement : reprend le cache "
                             "de pre-entrainement. ASL Citizen seulement.")
    parser.add_argument("--phonology-set", default="base", choices=("base", "fine"),
                        help="composantes predites avec --phonology : base (les 6 "
                             "d origine) ou fine (17 : + emplacement precis et de "
                             "fin, contact, main non dominante, pouce, repetition, "
                             "changements de la main ; PHONOLOGY_FINE)")
    parser.add_argument("--phonology-pretrain", action="store_true",
                        help="les tetes phonologiques aussi au pre-entrainement ; "
                             "elles passent ensuite a l affinage, leurs valeurs "
                             "etant les memes pour tous les signes")
    parser.add_argument("--no-prefetch", action="store_true",
                        help="preparer chaque epoch (augmentation, colonnes "
                             "derivees) APRES la precedente, comme avant. Par "
                             "defaut elle est preparee sur le CPU pendant que "
                             "le GPU entraine la precedente ; les nombres sont "
                             "les memes, seule la duree change.")
    parser.add_argument("--readout", default="last",
                        choices=("last", "mean", "attention"),
                        help="comment un GRU/LSTM rend sa reponse : etat final "
                             "(WLASL), moyenne des frames, ou moyenne aux poids "
                             "appris. Sur ASL Citizen l etat final arrive apres "
                             "~18 frames de repos et ne sort pas du hasard. "
                             "Avec --cell tcn : attention, ou sinon la moyenne.")
    parser.add_argument("--tcn-norm", default="none", choices=("none", "batch"),
                        help="TCN : BatchNormalization apres chaque convolution")
    parser.add_argument("--tcn-kernel", type=int, default=3,
                        help="TCN : taille du noyau des convolutions (defaut 3)")
    parser.add_argument("--tcn-spatial-dropout", action="store_true",
                        help="TCN : retirer des canaux entiers plutot que des "
                             "valeurs isolees")
    parser.add_argument("--tcn-dropout-end", action="store_true",
                        help="TCN : un seul dropout apres le dernier bloc, aucun "
                             "dans les blocs (aucune BatchNorm ne le suit alors)")
    parser.add_argument("--gcn-channels", default="64,64,128,128,256,256",
                        help="ST-GCN : largeur de chaque bloc (multiples de 4). "
                             "--units ne s y applique pas")
    parser.add_argument("--gcn-strides", default="1,1,2,1,2,1",
                        help="ST-GCN : pas dans le temps de chaque bloc ; leur "
                             "produit doit diviser 80")
    parser.add_argument("--gcn-adaptive", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="ST-GCN : graphe appris par-dessus le squelette (AAGCN)")
    parser.add_argument("--gcn-dropout", type=float, default=0.2,
                        help="ST-GCN : canaux retires a la sortie de chaque bloc")
    parser.add_argument("--gcn-inputs", default="pos,rel,bone,motion",
                        help="ST-GCN : canaux par point parmi pos, rel (relatif au "
                             "poignet de sa main), bone, motion, bone_motion ; "
                             "presence et confiance toujours")
    parser.add_argument("--gcn-derived", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="ST-GCN : les colonnes construites a la main (--rich, "
                             "--handshape-full) en flux a part, joint avant "
                             "l attention. --no-gcn-derived : le graphe seul")
    parser.add_argument("--gcn-precision", default="mixed_bfloat16",
                        choices=("float32", "mixed_bfloat16"),
                        help="ST-GCN : precision du tronc. bf16 : 2x le debit du "
                             "TF32 sur la RTX 4060, pas de mise a l echelle de la "
                             "perte ; attention et tete restent en float32")
    parser.add_argument("--spatial-aug", default="", metavar="ROT,SCALE,SHEAR",
                        help="augmentation spatiale par clip : rotation en degres "
                             "(+-ROT), echelle (1 +- SCALE), cisaillement (+-SHEAR), "
                             "ex. 10,0.1,0.1 (spatial_transform). Vide : aucune")
    parser.add_argument("--eval-every", type=int, default=1, metavar="N",
                        help="n evaluer le fold de test qu une epoch sur N, plus les "
                             "epochs des instantanes. Le plateau devient la moyenne "
                             "des epochs evaluees parmi les 30 dernieres. Une "
                             "graine, sans specialistes ni BatchNorm remesuree")
    parser.add_argument("--pair-specialists", default="", metavar="A/B,C/D",
                        help="apres l affinage de chaque fold, un specialiste par "
                             "paire de signes confondus (build_pair_specialist), "
                             "entraine sur les clips de la paire des signeurs "
                             "d entrainement. Il tranche quand les deux premiers "
                             "choix du modele sont exactement la paire. Le modele "
                             "n est pas modifie : les deux resultats sont notes, "
                             "sur le meme modele, donc apparies au fold pres.")
    parser.add_argument("--pair-epochs", type=int, default=30,
                        help="epochs de chaque specialiste, de ~256 clips augmentes "
                             "(la paire repetee) ; la seconde moitie est moyennee")
    parser.add_argument("--pair-lr", type=float, default=1e-4,
                        help="taux d Adam des specialistes : dix fois moins que "
                             "l affinage, qu ils prolongent")
    parser.add_argument("--lr-schedule", default="constant",
                        choices=("constant", "cosine", "cyclic"),
                        help="taux d Adam pendant l affinage : constant (1e-3, "
                             "comme toujours), demi-cosinus jusqu a --lr-floor x "
                             "1e-3 a la derniere epoch, ou cyclique (--lr-cycles "
                             "demi-cosinus apres --lr-cycle-start). Voir fine_tune_lr")
    parser.add_argument("--head-units", type=int, default=128,
                        help="unites de la couche dense avant la sortie (128 = la "
                             "tete de build_model, reglee a 100 signes). Autre "
                             "valeur : tete reconstruite par widen_head")
    parser.add_argument("--head-dropout", type=float, default=0.5,
                        help="dropout de cette couche (0.5 = celui de build_model)")
    parser.add_argument("--batch-scaling", default="none", choices=("none", "lr", "adam"),
                        help="adapter Adam de l AFFINAGE quand --batch differe de "
                             "--scale-from, k = batch / scale-from (scale_adam). "
                             "adam : regle de Malladi, comme --pretrain-scaling")
    parser.add_argument("--scale-from", type=int, default=32,
                        help="le lot pour lequel la recette a ete reglee (32)")
    parser.add_argument("--lr-cycles", type=int, default=5,
                        help="avec --lr-schedule cyclic : nombre de cycles, un "
                             "instantane a la fin de chacun")
    parser.add_argument("--lr-cycle-start", type=int, default=0, metavar="EPOCH",
                        help="avec --lr-schedule cyclic : taux constant jusqu a "
                             "cette epoch, les cycles ensuite")
    parser.add_argument("--snapshots", type=int, default=0, metavar="K",
                        help="mesurer aussi l ensemble de K instantanes que livre "
                             "train_final (repartis sur les 30 dernieres epochs ; "
                             "avec un taux cyclique, la fin de chaque cycle)")
    parser.add_argument("--lr-floor", type=float, default=0.01,
                        help="avec --lr-schedule cosine : taux final, en part du "
                             "taux de depart")
    parser.add_argument("--stream-fit", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="entrainer chaque epoch lot par lot (train_epoch), "
                             "preparee au fil de l eau (EpochChunks), au lieu de fit() "
                             "sur un tableau qu il recopie en entier. --no-stream-fit : "
                             "l ancien chemin, identique au bit pres aux runs d avant")
    parser.add_argument("--cache-eval", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="preparer les entrees de test une fois par fold (par "
                             "morceaux) plutot qu a chaque epoch : ~3 s par epoch de "
                             "moins, ~0.8 Go de plus a 1000 signes avec le visage")
    parser.add_argument("--memory-trace", action="store_true",
                        help="afficher la memoire (RSS) et son pic a chaque etape "
                             "(memory_mark) ; Linux seulement")
    parser.add_argument("--oof-top-k", type=int, default=0, metavar="K",
                        help="n enregistrer que les K meilleures reponses par clip "
                             "hors fold (normalisees), au lieu de toutes. 0 = toutes "
                             "(defaut). A 1000 signes, toutes pesent ~138 Mo par fold")
    parser.add_argument("--features-dir", default=None,
                        help="dossier de sequences (defaut : data/wlasl/features)")
    parser.add_argument("--vocab", type=int, default=50,
                        help="nombre de classes cibles, les mieux fournies "
                             "d'abord. Le dossier features peut en contenir "
                             "davantage (pre-entrainement) : sans ce filtre "
                             "la tache changerait silencieusement de taille.")
    parser.add_argument("--variants", default="all",
                        choices=("all", "dominant", "split"))
    parser.add_argument("--only-fold", default="",
                        help="numeros de folds a executer, separes par des "
                             "virgules, bases sur 1. Sert a reprendre un run "
                             "interrompu : la partition et les graines sont "
                             "celles du run complet, donc le resultat se "
                             "fusionne avec son partiel (merge_kfold.py). "
                             "--folds et --seed doivent etre inchanges.")
    parser.add_argument("--gate-pretrain", action="store_true",
                        help="appliquer le filtrage des mains a l echafaudage "
                             "aussi. Non filtre par defaut, parce que c est "
                             "ainsi que toutes les mesures ont ete faites : "
                             "filtrer rend la tache d echafaudage bien plus "
                             "apprenable (e120 0.745 contre 0.527) sans qu on "
                             "sache ce que cela donne apres affinage.")
    parser.add_argument("--pretrain-variants", default="",
                        choices=("", "all", "dominant", "split"),
                        help="filtrage des variantes pour l echafaudage de "
                             "pre-entrainement seulement. Vide = comme "
                             "--variants. 'all' lui rend les 14%% de clips que "
                             "'dominant' ecarte, au prix d etiquettes "
                             "contradictoires dont l echafaudage n a de toute "
                             "facon pas besoin.")
    parser.add_argument("--face", action="store_true",
                        help="20 points du visage apres la pose (FACE_SUBSET) et 20 "
                             "distances doigt-visage (add_face_features). Demande des "
                             "features extraites avec extract.py --face")
    parser.add_argument("--rich", action="store_true",
                        help="23 scalaires derives de x,y (profondeur, "
                             "configuration, emplacement, orientation)")
    parser.add_argument("--depth-proxy", action="store_true",
                        help="4 indices de profondeur derives de x,y")
    parser.add_argument("--no-z", action="store_true",
                        help="retire la profondeur (155 -> 104 dimensions)")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--smoothing-twins", type=float, default=0.0,
                        help="part du lissage donnee aux jumeaux du signe (variante "
                             "numerotee, meme entree Signbank), 0 a 1 ; 0 = le "
                             "lissage habituel (voir TWIN_TARGETS)")
    parser.add_argument("--tta", action="store_true",
                        help="moyenne la prediction avec celle du miroir")
    parser.add_argument("--seeds", type=int, default=1,
                        help="modeles par fold, moyennes (ensemble)")
    parser.add_argument("--pretrain-epochs", type=int, default=60)
    parser.add_argument("--shared-pretrain", action="store_true",
                        help="un seul pre-entrainement par fold, partage par "
                             "toutes les graines. 2.7x plus rapide a 5 graines, "
                             "mais les graines partent des memes poids et "
                             "divergent moins, donc l ensemble peut rapporter "
                             "moins.")
    parser.add_argument("--pretrain-cache", default="", metavar="DOSSIER",
                        help="garder chaque pre-entrainement (un par fold et "
                             "graine) dans ce dossier, et le reprendre s il y "
                             "est deja : un run qui reprend donne exactement le "
                             "resultat d un run qui pre-entraine. Refuse un "
                             "cache fait avec d autres options, un autre code "
                             "ou un autre materiel.")
    parser.add_argument("--pretrain-probe", default="",
                        help="points de mesure du pre-entrainement, en epochs, "
                             "separes par des virgules : un seul "
                             "pre-entrainement est fait jusqu au plus grand, "
                             "et l affinage repart des poids de chacun")
    parser.add_argument("--pretrain-vocab", type=int, default=0,
                        help="pre-entraine sur les N gloses les mieux fournies "
                             "avant d'affiner sur le sous-ensemble cible")
    parser.add_argument("--confidence", action="store_true",
                        help="donner la confiance de chaque main comme valeur "
                             "continue, en plus du drapeau binaire. Le modele "
                             "ne peut aujourd hui pas distinguer une main a "
                             "0.71 d une a 0.99.")
    parser.add_argument("--gate", type=float, default=0.0, metavar="X",
                        help="seuil de confiance applique A L ENTRAINEMENT, sur "
                             "des features extraites avec --raw")
    parser.add_argument("--gate-soft", action="store_true",
                        help="sous le seuil, garder les coordonnees et ne "
                             "baisser que le drapeau, au lieu de tout mettre a "
                             "zero : le modele garde la position et la confiance "
                             "lui dit de s en defier")
    parser.add_argument("--gate-inside", type=float, default=0.0, metavar="X",
                        help="part minimale des points dans l image")
    parser.add_argument("--gate-conflict", action="store_true",
                        help="appliquer l arbitrage des mains inventees")
    parser.add_argument("--interpolate", type=int, default=0, metavar="N",
                        help="combler les disparitions de main de N frames ou "
                             "moins par interpolation lineaire")
    parser.add_argument("--smooth", type=int, default=0, metavar="W",
                        help="lissage temporel des mains sur W frames, pondere "
                             "par la confiance (exige --confidence)")
    parser.add_argument("--hand-dropout", type=float, default=0.0,
                        help="probabilite d effacer une main sur un intervalle, "
                             "a l entrainement, pour encaisser les pertes de "
                             "detection en direct")
    parser.add_argument("--max-train-signers", type=int, default=0, metavar="N",
                        help="limiter l ENTRAINEMENT a N signeurs, les folds de "
                             "test restant intacts. Mesure ce qu apporte chaque "
                             "signeur supplementaire, independamment du nombre "
                             "de clips.")
    parser.add_argument("--max-per-class", type=int, default=0, metavar="N",
                        help="plafonner a N clips par glose, pour mesurer la "
                             "courbe d apprentissage et donc la valeur "
                             "marginale d un clip supplementaire")
    parser.add_argument("--tip-confidence", action="store_true",
                        help="confiance de chaque bout de doigt (10 colonnes). "
                             "La moyenne par main masque l occlusion : quand la "
                             "main se met de profil et que les doigts passent "
                             "derriere la paume, la confiance des bouts tombe "
                             "de 0.79 a 0.45. Exige --raw a l extraction.")
    parser.add_argument("--handshape", action="store_true",
                        help="8 scalaires d opposition du pouce, que le "
                             "repliement ne porte pas")
    parser.add_argument("--handshape-full", action="store_true",
                        help="26 scalaires : opposition, ouverture, ecartement")
    parser.add_argument("--symmetry", action="store_true",
                        help="deux scalaires de symetrie entre les mains")
    parser.add_argument("--vocab-from", default=None,
                        help="choisir les gloses d apres CE dossier de features. "
                             "Comparer deux detecteurs sans cela refait le "
                             "confondu cheap3 : chacun selectionne son propre "
                             "vocabulaire, et un tiers de l ecart vient de la.")
    parser.add_argument("--clips-from", default=None,
                        help="ne garder que les clips presents dans CE dossier. "
                             "Un meilleur detecteur sauve des clips que l autre "
                             "a rejetes ; sans cela on mesure aussi ce surplus "
                             "de donnees, pas seulement la qualite des features.")
    args = parser.parse_args()
    device = compute_device(args.deterministic)
    print(f"calcul sur {device}"
          f"{', deterministe' if args.deterministic else ''}")

    if args.confidence and args.no_z:
        parser.error("--confidence vient des features RTMPose, --no-z des "
                     "features MediaPipe : les deux ensemble n ont pas de sens")

    gating = (args.gate > 0.0 or args.gate_inside > 0.0 or args.gate_conflict)

    if args.tip_confidence and not args.confidence:
        parser.error("--tip-confidence s ajoute a --confidence : la regle "
                     "d echange au miroir suppose les deux (queue de 12)")

    only_folds = {int(x) for x in args.only_fold.split(",") if x.strip()}
    if only_folds and not only_folds <= set(range(1, args.folds + 1)):
        parser.error(f"--only-fold hors de 1..{args.folds} : "
                     f"{sorted(only_folds - set(range(1, args.folds + 1)))}")

    if args.pretrain_cache and not args.pretrain_vocab:
        parser.error("--pretrain-cache demande --pretrain-vocab")
    if args.phonology_pretrain and not (args.phonology and args.pretrain_vocab):
        parser.error("--phonology-pretrain demande --phonology et --pretrain-vocab")
    tcn_options = dict(tcn_norm=args.tcn_norm, tcn_kernel=args.tcn_kernel,
                       tcn_spatial_dropout=args.tcn_spatial_dropout,
                       tcn_dropout_end=args.tcn_dropout_end)
    # Une option TCN sur un autre modele ne ferait rien, sans le dire.
    if args.cell != "tcn" and any(
            tcn_options[k] != defaults_ for k, defaults_ in
            (("tcn_norm", "none"), ("tcn_kernel", 3), ("tcn_spatial_dropout", False),
             ("tcn_dropout_end", False))):
        parser.error("--tcn-norm, --tcn-kernel, --tcn-spatial-dropout et "
                     "--tcn-dropout-end demandent --cell tcn")
    custom_head = args.head_units != 128 or args.head_dropout != 0.5
    if custom_head and args.pretrain_vocab:
        parser.error("--head-units / --head-dropout : pas encore avec --pretrain-vocab "
                     "(le transfert des poids suppose la tete de build_model)")
    if args.lr_schedule == "cyclic" and (
            args.lr_cycles < 1 or not 0 <= args.lr_cycle_start < args.epochs
            or (args.epochs - args.lr_cycle_start) // args.lr_cycles < 2):
        parser.error("--lr-schedule cyclic : il faut au moins 2 epochs par cycle "
                     "apres --lr-cycle-start")
    try:
        args.gcn_channels = [int(v) for v in str(args.gcn_channels).split(",")]
        args.gcn_strides = [int(v) for v in str(args.gcn_strides).split(",")]
    except ValueError:
        parser.error("--gcn-channels et --gcn-strides : des entiers separes par des virgules")
    if args.smoothing_twins:
        if not 0 < args.smoothing_twins <= 1:
            parser.error("--smoothing-twins : entre 0 et 1")
        if args.label_smoothing <= 0:
            parser.error("--smoothing-twins repartit le lissage : il faut --label-smoothing")
        if args.pretrain_vocab:
            parser.error("--smoothing-twins : table faite pour le vocabulaire cible, "
                         "pas avec --pretrain-vocab")
    args.gcn_inputs = [v.strip() for v in str(args.gcn_inputs).split(",") if v.strip()]
    if args.cell == "stgcn":
        if len(args.gcn_channels) != len(args.gcn_strides):
            parser.error("--gcn-channels et --gcn-strides : un pas par bloc")
        if any(c % 4 for c in args.gcn_channels):
            parser.error("--gcn-channels : multiples de 4 (quatre branches temporelles)")
        if MAX_LEN % int(np.prod(args.gcn_strides)):
            parser.error(f"--gcn-strides : leur produit doit diviser {MAX_LEN}")
        if set(args.gcn_inputs) - set(stgcn.INPUT_CHANNELS):
            parser.error(f"--gcn-inputs : parmi {', '.join(stgcn.INPUT_CHANNELS)}")
    spatial = None
    if args.spatial_aug:
        try:
            spatial = tuple(float(v) for v in args.spatial_aug.split(","))
        except ValueError:
            spatial = ()
        if len(spatial) != 3 or min(spatial) < 0 or spatial[1] >= 1:
            parser.error("--spatial-aug : ROT,SCALE,SHEAR, positifs, SCALE < 1")
        if not args.fast_prep:
            parser.error("--spatial-aug demande --fast-prep (augment_batch_fast)")
    if args.eval_every < 1:
        parser.error("--eval-every : au moins 1")
    if args.eval_every > 1 and (args.seeds != 1 or args.pair_specialists
                                or args.bn_recalibration or args.pretrain_probe):
        parser.error("--eval-every : une graine, sans specialistes, BatchNorm "
                     "remesuree ni sondes (les autres chemins lisent chaque epoch)")
    fingerprint = pretrain_fingerprint(args, device) if args.pretrain_cache else None
    defaults = {action.dest: action.default for action in parser._actions}
    cached_folds = []

    probes = sorted({int(x) for x in args.pretrain_probe.split(",") if x.strip()})
    if probes:
        if not args.pretrain_vocab:
            parser.error("--pretrain-probe demande --pretrain-vocab")
        if min(probes) < 1:
            parser.error("les sondes doivent etre des epochs >= 1")
        args.pretrain_epochs = max(probes)

    records = cached_sequences(args.variants, args.features_dir,
                               use_cache=not args.no_load_cache,
                               with_confidence=args.confidence,
                               with_meta=gating,
                               with_tips=args.tip_confidence,
                               with_face=args.face)

    memory_mark("chargement", args.memory_trace)

    if args.clips_from:
        reference = load_sequences(args.variants, args.clips_from, metadata_only=True)
        allowed = {r["video_id"] for r in reference}
        before = len(records)
        records = [r for r in records if r["video_id"] in allowed]
        print(f"clips restreints a {args.clips_from} : {before} -> {len(records)}")

    # Le dossier features contient 100 gloses depuis le pre-entrainement ;
    # on restreint aux N cibles pour que la tache reste comparable.
    if args.vocab_from:
        reference = load_sequences(args.variants, args.vocab_from, metadata_only=True)
    else:
        reference = records

    # Par rang ASL-LEX si les clips en portent un, sinon par nombre de clips.
    target = top_glosses(reference, args.vocab)
    records = [r for r in records if r["gloss"] in target]

    if args.vocab_from:
        own = collections.Counter(r["gloss"] for r in records)
        missing = sorted(target - set(own))
        print(f"vocabulaire repris de {args.vocab_from}"
              + (f" ; {len(missing)} gloses absentes ici : {missing}" if missing else ""))

    if args.max_per_class:
        # Tirage aleatoire a graine fixe, et non les N premiers : l ordre des
        # fichiers suit le video_id, qui correle avec le signeur, donc
        # tronquer appauvrirait la diversite des signeurs en plus du nombre.
        picker = np.random.default_rng(0)
        grouped = collections.defaultdict(list)
        for record in records:
            grouped[record["gloss"]].append(record)
        capped = []
        for gloss, items in grouped.items():
            if len(items) <= args.max_per_class:
                capped.extend(items)
            else:
                chosen = picker.choice(len(items), args.max_per_class, replace=False)
                capped.extend(items[i] for i in chosen)
        print(f"plafond {args.max_per_class} clips par glose : "
              f"{len(records)} -> {len(capped)} sequences")
        records = capped

    glosses = sorted({r["gloss"] for r in records})
    index = {g: i for i, g in enumerate(glosses)}
    if args.smoothing_twins:
        groups = twin_groups(args.features_dir or FEATURES_DIR, glosses)
        set_twin_targets(twin_targets(groups, args.label_smoothing, args.smoothing_twins))
        print(f"lissage vers les jumeaux : {sum(1 for g in groups if g)} gloses sur "
              f"{len(glosses)} en ont ; {args.smoothing_twins:.0%} du lissage "
              f"({args.label_smoothing}) leur va")

    # Ici, tant que `index` est le dictionnaire des gloses : la boucle de
    # pre-entrainement reutilise ce nom plus bas.
    pair_ids = []
    for item in filter(None, (p.strip() for p in args.pair_specialists.split(","))):
        names = [n.strip() for n in item.split("/")]
        if len(names) != 2 or names[0] == names[1] or not all(names):
            parser.error(f"--pair-specialists : {item!r} n est pas une paire A/B")
        unknown = [n for n in names if n not in index]
        if unknown:
            parser.error(f"--pair-specialists : {', '.join(unknown)} hors du vocabulaire")
        pair_ids.append((index[names[0]], index[names[1]]))

    # Rempli sur place : np.stack d une liste de clips deja rembourres en
    # gardait une seconde copie (1.4 Go a 1000 signes avec le visage).
    features = np.empty((len(records), MAX_LEN, records[0]["features"].shape[1]),
                        dtype=np.float32)
    for position, record in enumerate(records):
        features[position] = pad_sequence(record["features"])
    labels = np.array([index[r["gloss"]] for r in records], dtype=np.int32)
    signers = np.array([r["signer_id"] for r in records])

    print(f"{len(records)} sequences, {len(glosses)} gloses, "
          f"{len(set(signers))} signeurs")
    # La profondeur est retiree JUSTE avant le modele, pas ici : mirror() et
    # augment_batch() travaillent sur la disposition complete a 155 colonnes
    # (indices des mains, des drapeaux et de la pose codes en dur). Couper
    # d'abord decalerait tous ces indices.
    keep_columns = drop_z_indices(features.shape[2]) if args.no_z else None

    # Disposition construite a la main des qu il y a une queue : from_dim ne
    # peut pas la deviner sans ambiguite (voir son docstring).
    tail = (2 if args.confidence else 0) + (10 if args.tip_confidence else 0)
    layout = Layout.from_dim(features.shape[2] - tail)
    layout.tail = tail
    if args.face:
        layout.face_points = len(FACE_SUBSET)

    # Les deux agissent sur la disposition BRUTE, avant mirror et avant le
    # passage au modele : combler puis lisser une trajectoire n a de sens que
    # sur des coordonnees, pas sur des scalaires derives.
    if gating:
        scores = np.stack([pad_sequence(r["meta"]["hand_scores"]) for r in records])
        inside = np.stack([pad_sequence(r["meta"]["hand_inside"]) for r in records])
        conflict = np.stack([
            pad_sequence(r["meta"]["hand_conflict"].astype(np.float32)[:, None])[:, 0]
            for r in records]).astype(bool)

        before = float((features[..., layout.left_flag] > 0.5).mean()
                       + (features[..., layout.right_flag] > 0.5).mean()) / 2.0
        features = gate_hands(features, layout, scores, inside, conflict,
                              threshold=args.gate, soft=args.gate_soft,
                              inside_threshold=args.gate_inside,
                              use_conflict=args.gate_conflict)
        after = float((features[..., layout.left_flag] > 0.5).mean()
                      + (features[..., layout.right_flag] > 0.5).mean()) / 2.0
        print(f"filtrage a l entrainement : seuil {args.gate}"
              f"{' doux' if args.gate_soft else ' dur'}"
              f"{f', hors-cadre {args.gate_inside}' if args.gate_inside else ''}"
              f"{', conflits' if args.gate_conflict else ''}"
              f"   mains gardees {before:.1%} -> {after:.1%}")

    if args.interpolate:
        filled = int((features[..., layout.left_flag] > 0.5).sum()
                     + (features[..., layout.right_flag] > 0.5).sum())
        features = interpolate_gaps(features, layout, args.interpolate)
        after = int((features[..., layout.left_flag] > 0.5).sum()
                    + (features[..., layout.right_flag] > 0.5).sum())
        # Le denominateur est le nombre de CRENEAUX de main (deux par frame),
        # padding inclus ; diviser par les frames donnerait un taux sur 2.
        slots = features[..., 0].size * 2
        print(f"interpolation (<= {args.interpolate} frames) : "
              f"{after - filled} mains comblees sur {slots} creneaux, "
              f"{filled / slots:.1%} -> {after / slots:.1%}")

    if args.smooth:
        features = smooth_confidence(features, layout, args.smooth)
        print(f"lissage pondere par la confiance sur {args.smooth} frames")

    if not args.pretrain_vocab:
        # Les sequences sont maintenant dans `features`, les confiances dans
        # les tableaux du filtrage : les garder aussi dans les enregistrements
        # coutait ~1.2 Go a 1000 signes, pour rien (la suite ne lit que la
        # glose et le rang). Avec --pretrain-vocab, cached_sequences peut
        # rendre ces MEMES enregistrements a l echafaudage : on n y touche pas.
        for record in records:
            record.pop("features", None)
            record.pop("meta", None)
        release_memory()
    memory_mark(f"tableau features {features.shape} ({features.nbytes >> 20} Mo)",
                args.memory_trace)

    def to_model(batch):
        # Les indices de profondeur se calculent sur la disposition COMPLETE
        # (positions des mains et de la pose codees en dur), donc avant la
        # selection de colonnes.
        pieces = []
        if args.rich:
            pieces.append(add_rich_features(batch, layout)[:, :, -23:])
        elif args.depth_proxy:
            pieces.append(add_depth_proxy(batch)[:, :, -4:])
        if args.face:
            pieces.append(add_face_features(batch, layout))
        if args.symmetry:
            pieces.append(add_symmetry(batch, layout)[:, :, -2:])
        if args.handshape or args.handshape_full:
            width = 26 if args.handshape_full else 8
            pieces.append(add_handshape(batch, layout,
                                        full=args.handshape_full)[:, :, -width:])

        if keep_columns is not None:
            batch = batch[:, :, keep_columns]

        if pieces:
            batch = np.concatenate([batch] + pieces, axis=-1)

        return batch

    # Temps de preparation des epochs (CPU) et temps ou l entrainement l a
    # attendue : si l attente grandit, c est la preparation qui limite.
    timing = {"prepare": 0.0, "wait": 0.0, "epochs": 0}
    PREP_CHUNKS = 16
    prep_pool = (concurrent.futures.ThreadPoolExecutor(max_workers=args.prep_threads)
                 if args.fast_prep else None)

    def prepared_epochs(x, y, count, classes, rng, extra=None, lazy=False):
        """Les `count` epochs d entrainement : lots melanges, augmentes, mis
        en colonnes. `extra` : d autres etiquettes alignees sur x (les
        composantes phonologiques), melangees dans le meme ordre ; la cible
        devient alors une liste, une entree par sortie du modele.

        Chaque epoch est preparee sur le CPU (numpy) PENDANT que le GPU
        entraine la precedente ; avant, les deux alternaient et le GPU
        attendait le tiers du temps. Un seul fil de preparation, qui tire
        dans `rng` exactement dans le meme ordre qu avant, et jamais une epoch
        de trop : l etat du generateur a la fin (que --pretrain-cache
        enregistre) est le meme, et les resultats aussi, au bit pres.
        """
        def prepare():
            started = time.perf_counter()
            order = rng.permutation(len(x))
            if args.fast_prep:
                # Une graine par morceau, tiree de rng : le resultat ne depend
                # pas du nombre de fils ni de l ordre ou ils finissent.
                seeds = rng.integers(0, 2 ** 63, size=PREP_CHUNKS)
                parts = np.array_split(order, PREP_CHUNKS)

                def built(i):
                    part = augment_batch_fast(x[parts[i]], np.random.default_rng(seeds[i]),
                                              layout, args.hand_dropout, spatial)
                    if args.velocity:
                        part = add_velocity(part)
                    return to_model(part).astype(np.float32, copy=False)

                if lazy:
                    # Calcule au fil de fit() (EpochChunks) : memes morceaux,
                    # memes graines, tires ici dans le meme ordre.
                    batch = EpochChunks([len(p) for p in parts], built, prep_pool)
                    target = y[order]
                    if args.label_smoothing > 0:
                        target = tf.keras.utils.to_categorical(target, classes)
                    if extra is not None:
                        target = [target] + [labels_[order] for labels_ in extra]
                    timing["prepare"] += time.perf_counter() - started
                    return batch, target
                # Chaque morceau ecrit A SA PLACE dans le lot : les assembler
                # puis les recoller (np.concatenate) doublait le lot en
                # memoire, 1.2 Go a 1000 signes. float32 : la conversion que
                # Keras faisait de toute facon a l entree du modele.
                batch = np.empty((len(order), x.shape[1], feature_dim), dtype=np.float32)
                bounds = np.cumsum([0] + [len(p) for p in parts])

                def piece(i):
                    part = augment_batch_fast(x[parts[i]], np.random.default_rng(seeds[i]),
                                              layout, args.hand_dropout, spatial)
                    if args.velocity:
                        part = add_velocity(part)
                    batch[bounds[i]:bounds[i + 1]] = to_model(part)

                list(prep_pool.map(piece, range(PREP_CHUNKS)))
            else:
                batch = augment_batch(x[order], rng, layout, args.hand_dropout)
                if args.velocity:
                    batch = add_velocity(batch)
            target = y[order]
            if args.label_smoothing > 0:
                target = tf.keras.utils.to_categorical(target, classes)
            if extra is not None:
                target = [target] + [labels_[order] for labels_ in extra]
            ready = (batch if args.fast_prep else to_model(batch)), target
            timing["prepare"] += time.perf_counter() - started
            return ready

        if args.no_prefetch:
            for _ in range(count):
                yield prepare()
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(prepare) if count else None
            for index in range(count):
                waited = time.perf_counter()
                ready = pending.result()
                timing["wait"] += time.perf_counter() - waited
                timing["epochs"] += 1
                pending = pool.submit(prepare) if index + 1 < count else None
                yield ready

    def train_pair_specialists(trained, train_x, train_y, eval_x, mirror_x, test_y, rng):
        """Un specialiste par paire de --pair-specialists, depuis `trained`.

        Rend, par paire : p (probabilite du PREMIER signe) sur tous les clips
        de test, moyennee sur la seconde moitie des epochs comme le plateau du
        modele ; la meme p par epoch sur les seuls clips de la paire (la
        courbe) ; et la precision d entrainement par epoch, qui dit si le
        specialiste separe au moins les signeurs qu il voit.
        """
        runs = {}
        half = args.pair_epochs // 2
        for first, second in pair_ids:
            pick = np.isin(train_y, [first, second])
            pair_x = train_x[pick]
            pair_y = (train_y[pick] == second).astype(np.int32)   # 0 = premier
            repeat = max(1, round(PAIR_EPOCH_CLIPS / len(pair_x)))
            pair_x = np.tile(pair_x, (repeat, 1, 1))
            pair_y = np.tile(pair_y, repeat)
            in_pair = np.isin(test_y, [first, second])
            specialist = build_pair_specialist(trained, first, second, args.pair_lr,
                                               args.clipnorm or None, args.label_smoothing)
            curve, train_curve = [], []
            tail_sum = np.zeros(len(test_y))
            for epoch, (batch_x, batch_y) in enumerate(
                    prepared_epochs(pair_x, pair_y, args.pair_epochs, 2, rng)):
                history = specialist.fit(batch_x, batch_y, batch_size=args.batch,
                                         epochs=1, verbose=0)
                train_curve.append(float(history.history["accuracy"][0]))
                p = eval_x.predict(specialist)[:, 0]
                if args.tta:
                    p = (p + mirror_x.predict(specialist)[:, 0]) / 2
                curve.append(p[in_pair])
                if epoch >= half:
                    tail_sum += p
            runs[(first, second)] = {"p": tail_sum / (args.pair_epochs - half),
                                     "curve": np.array(curve), "train": train_curve}
        return runs

    # La velocite double les colonnes BRUTES uniquement : add_velocity est
    # appliquee avant to_model, donc les scalaires derives sont ajoutes APRES
    # le doublement et ne sont pas doubles. Multiplier le total, comme le
    # faisait ce calcul, annoncait 310 colonnes pour 261 reelles — le modele
    # etait construit a la mauvaise taille et levait une erreur de forme au
    # premier batch. Le defaut dormait depuis toujours : --velocity n avait
    # jamais ete combine avec --rich.
    raw_dim = len(keep_columns) if keep_columns is not None else features.shape[2]
    base_dim = raw_dim * (2 if args.velocity else 1)
    if args.cell == "stgcn":
        # Le graphe lit la disposition brute : points du visage (--face) en
        # plus, confiances de main en queue (--confidence).
        tcn_options["gcn"] = dict(
            face_points=layout.face_points, confidence=bool(args.confidence),
            channels=tuple(args.gcn_channels), strides=tuple(args.gcn_strides),
            adaptive=args.gcn_adaptive, dropout=args.gcn_dropout,
            skeleton_inputs=tuple(args.gcn_inputs), precision=args.gcn_precision,
            derived=args.gcn_derived)
        print(f"ST-GCN : {stgcn.node_count(layout.face_points)} points, blocs "
              f"{args.gcn_channels}, pas {args.gcn_strides}, entrees {args.gcn_inputs}, "
              f"{'graphe appris' if args.gcn_adaptive else 'squelette fixe'}, "
              f"{args.gcn_precision}" + ("" if args.gcn_derived else ", sans colonnes derivees"))

    if args.symmetry:
        base_dim += 2
    if args.handshape or args.handshape_full:
        base_dim += 26 if args.handshape_full else 8
    if args.rich:
        base_dim += 23
    elif args.depth_proxy:
        base_dim += 4

    if args.face:
        base_dim += 2 * 2 * len(FACE_TARGETS)
    feature_dim = base_dim

    # Le ST-GCN lit les colonnes brutes comme des articulations : il lui faut
    # la disposition brute telle quelle, ni doublee par la velocite, ni
    # amputee de z.
    if args.cell == "stgcn" and (args.velocity or keep_columns is not None):
        parser.error("--cell stgcn est incompatible avec --velocity et --no-z")
    print(f"entree : ({features.shape[1]}, {feature_dim}), "
          f"{args.units} unites {args.cell}, budget {args.epochs} epochs\n")

    folds, loads = signer_folds(records, args.folds, args.seed)
    print(f"taille des folds (clips) : {loads}\n")

    # Le generateur est cree PAR (fold, graine), dans la boucle ci-dessous, et
    # non ici : un flux unique traversant le run rendait chaque fold dependant
    # de ceux qui le precedent, et --only-fold irreproductible.
    scores = []
    histories = []
    recal_histories = []
    specialist_histories = []
    pair_reports = []
    out_of_fold = []
    seed_curves = []
    pretrain_curves = []

    # Sans sonde, une seule "sonde" implicite : le comportement d avant.
    probe_list = probes if probes else [None]
    probe_histories = {probe: [] for probe in probe_list}

    pretrain_x = pretrain_y = None
    if args.pretrain_vocab:
        # Pre-entrainement sur un vocabulaire plus large : les gloses hors
        # cible sont inutiles comme classes (trop peu de clips chacune) mais
        # leurs sequences apprennent quand meme les regularites du mouvement
        # des mains et du corps. On affine ensuite sur les classes visees.
        # Le MEME extracteur et les MEMES colonnes que l affinage : sans
        # --features-dir cet appel relisait le dossier par defaut (MediaPipe,
        # 155 colonnes) pour pre-entrainer un modele affine ensuite sur 129.
        # Les variantes se filtrent separement : voir --pretrain-variants.
        # Les confiances par main ne sont lues que si l echafaudage est
        # filtre : sans elles, --gate-pretrain plantait sur r["meta"] vide.
        extra = cached_sequences(args.pretrain_variants or args.variants,
                                 args.features_dir,
                                 use_cache=not args.no_load_cache,
                                 with_confidence=args.confidence,
                                 with_meta=gating and args.gate_pretrain,
                                 with_tips=False,
                                 with_face=args.face)
        # Les n premiers signes CIBLE COMPRISE, comme pour WLASL : avec ASL
        # Citizen, --pretrain-vocab 400 donne les rangs 1 a 400.
        wide = top_glosses(extra, args.pretrain_vocab)
        extra = [r for r in extra if r["gloss"] in wide]

        wide_index = {g: i for i, g in enumerate(sorted(wide))}
        pretrain_x = np.stack([pad_sequence(r["features"]) for r in extra])
        pretrain_y = np.array([wide_index[r["gloss"]] for r in extra], dtype=np.int32)
        pretrain_signers = np.array([r["signer_id"] for r in extra])

        if gating and args.gate_pretrain:
            # Hors de ce drapeau, l echafaudage voit les features BRUTES,
            # les deux mains toujours presentes. Toutes les mesures de ce
            # projet ont ete faites ainsi, y compris le 0.7413 : filtrer ici
            # serait une autre configuration, pas une correction.
            pretrain_x = gate_hands(
                pretrain_x, layout,
                np.stack([pad_sequence(r["meta"]["hand_scores"]) for r in extra]),
                np.stack([pad_sequence(r["meta"]["hand_inside"]) for r in extra]),
                np.stack([
                    pad_sequence(r["meta"]["hand_conflict"].astype(np.float32)[:, None])[:, 0]
                    for r in extra]).astype(bool),
                threshold=args.gate, soft=args.gate_soft,
                inside_threshold=args.gate_inside,
                use_conflict=args.gate_conflict)
            print("echafaudage filtre comme la cible (--gate-pretrain)")
        chosen = args.pretrain_variants or args.variants
        note = "" if chosen == args.variants else f", variantes {chosen}"
        print(f"pre-entrainement : {len(extra)} sequences, "
              f"{len(wide)} gloses{note}\n")

    phonology = pre_phonology = None
    phonology_sizes = []
    if args.phonology:
        components = PHONOLOGY_SETS[args.phonology_set]
        table = phonology_table(args.features_dir or FEATURES_DIR, components)
        used = {r["gloss"] for r in records}
        if pretrain_x is not None:
            used |= {r["gloss"] for r in extra}
        absent = sorted(used - set(table))
        if absent:
            parser.error(f"--phonology : {len(absent)} gloses absentes d ASL-LEX "
                         f"({', '.join(absent[:5])}...)")
        # Un vocabulaire par composante, sur la cible ET l echafaudage : les
        # tetes ont la meme taille au pre-entrainement et a l affinage, et
        # peuvent passer de l un a l autre.
        values = [sorted({table[g][k] for g in used} - {None})
                  for k in range(len(components))]
        phonology_sizes = [len(v) for v in values]

        def encode(items):
            return [np.array([values[k].index(table[r["gloss"]][k])
                              if table[r["gloss"]][k] is not None else -1
                              for r in items], dtype=np.int32)
                    for k in range(len(components))]

        phonology = encode(records)
        if pretrain_x is not None:
            pre_phonology = encode(extra)
        print("phonologie (poids {}) : {}\n".format(args.phonology, ", ".join(
            f"{c.split('.')[0]} {n}" for c, n in zip(components, phonology_sizes))))

    # Une graine, sans specialistes ni BatchNorm remesuree : on ne garde pas
    # les probabilites de chaque epoch (EpochRecord), seulement ce que la
    # suite en tire. Sinon, toutes, comme avant.
    light_curves = args.seeds == 1 and not pair_ids and not args.bn_recalibration
    fine_window = range(max(args.epochs - 30, 0), args.epochs)
    # L ensemble d instantanes que livre train_final, mesure ici sur chaque
    # fold : la moyenne des 30 dernieres epochs n en est qu une approximation,
    # et un taux cyclique la fausserait.
    snapshot_list = (snapshot_epochs(args.epochs, args.snapshots, args.lr_schedule,
                                     args.lr_cycles, args.lr_cycle_start)
                     if args.snapshots or args.lr_schedule == "cyclic" else [])
    snapshot_scores = []
    if snapshot_list:
        print(f"ensemble d instantanes mesure : epochs {snapshot_list}\n")

    for fold_index, held in enumerate(folds, start=1):
        if only_folds and fold_index not in only_folds:
            # On saute DANS la boucle : enumerate garde donc son index, et
            # les graines seed + fold_index * 100 + seed_index restent celles
            # du run complet. Filtrer `folds` en amont renumeroterait tout.
            continue

        test_mask = np.isin(signers, list(held))
        train_mask = ~test_mask

        if args.max_train_signers:
            # On sous-echantillonne les signeurs d ENTRAINEMENT en laissant le
            # fold de test tel quel : sinon reduire le vivier changerait aussi
            # la difficulte du test, et l effet mesure serait confondu.
            pool = sorted({int(x) for x in signers[train_mask]})
            picker = np.random.default_rng(1000 + fold_index)
            keep_signers = picker.choice(
                pool, min(args.max_train_signers, len(pool)), replace=False)
            narrowed = train_mask & np.isin(signers, keep_signers)
            print(f"    signeurs d entrainement {len(pool)} -> {len(keep_signers)}, "
                  f"clips {int(train_mask.sum())} -> {int(narrowed.sum())}", flush=True)
            train_mask = narrowed

        # Sans copie (Rows) : les clips sont lus dans `features` au besoin.
        train_x = Rows(features, np.flatnonzero(train_mask))
        train_y = labels[train_mask]
        train_phonology = ([labels_[train_mask] for labels_ in phonology]
                           if phonology is not None else None)

        # Sans copie non plus (Rows) : seules les entrees du modele sont
        # calculees, par morceaux, a chaque prediction (LazyInputs).
        test_x = Rows(features, np.flatnonzero(test_mask))
        test_y = labels[test_mask]

        # Entrees de test calculees par morceaux a chaque prediction
        # (LazyInputs), en float32 : la conversion que Keras fait de toute
        # facon a l entree du modele.
        def model_ready(batch):
            return to_model(add_velocity(batch) if args.velocity else batch
                            ).astype(np.float32, copy=False)

        def mirrored_ready(batch):
            return model_ready(mirror(batch, layout))

        eval_x = LazyInputs(test_x, model_ready, cache=args.cache_eval)
        mirror_x = LazyInputs(test_x, mirrored_ready, cache=args.cache_eval)
        # 3000 clips d entrainement, ni augmentes ni sous dropout : la
        # precision d entrainement "propre" affichee pendant l affinage. Tirage
        # a part (graine du fold) : le generateur de l entrainement n y est
        # pour rien, donc le run est le meme qu avant.
        seen = np.random.default_rng(10_000 + fold_index).choice(
            len(train_x), min(3000, len(train_x)), replace=False)
        train_eval_x = LazyInputs(Rows(features, train_x.index[seen]), model_ready,
                                  cache=args.cache_eval)
        train_eval_y = train_y[seen]
        memory_mark(f"fold {fold_index} : tableaux du fold", args.memory_trace)

        # Un modele par graine ; leurs probabilites sont moyennees. Les
        # graines divergent beaucoup ici (les folds vont de 0.31 a 0.44),
        # et c'est precisement cette variance que l'ensemble convertit en
        # precision.
        curves = []
        recal_curves = []
        specialist_runs = []
        probe_curves = {probe: [] for probe in probe_list}
        # Jamais partage ENTRE folds : le pre-entrainement exclut les signeurs
        # du fold de test, donc le reutiliser ailleurs serait une fuite.
        shared = None
        for seed_index in range(args.seeds):
            tf.keras.utils.set_random_seed(args.seed + fold_index * 100 + seed_index)
            # Meme convention que la graine TensorFlow ci-dessus, pour que le
            # fold N soit identique qu il tourne seul ou dans le run complet.
            rng = np.random.default_rng(args.seed + fold_index * 100 + seed_index)
            model = build_model(len(glosses), args.units, feature_dim,
                                args.cell, args.label_smoothing, args.project,
                                raw_dim=raw_dim, readout=args.readout,
                                clipnorm=args.clipnorm or None,
                                layer_norm=args.layer_norm, **tcn_options)
            if custom_head:
                model = widen_head(model, args.head_units, args.head_dropout,
                                   args.label_smoothing, args.clipnorm or None)

            reuse = args.shared_pretrain and shared is not None
            pretrain_now = pretrain_x is not None and not reuse

            cached = None
            if pretrain_now and args.pretrain_cache:
                cache_path = os.path.join(args.pretrain_cache,
                                          f"fold{fold_index}_seed{seed_index}.pkl")
                cached = load_pretrain(cache_path, fingerprint, defaults)

            if pretrain_now and cached is None:
                # Les signeurs du fold de test sont exclus du pre-entrainement
                # aussi, sinon le modele les aurait vus avant l'affinage.
                keep = ~np.isin(pretrain_signers, list(held))
                head = build_model(len(set(pretrain_y)), args.units, feature_dim,
                                   args.cell, args.label_smoothing, args.project,
                                   raw_dim=raw_dim, readout=args.readout,
                                   clipnorm=args.clipnorm or None,
                                   layer_norm=args.layer_norm, **tcn_options)
                snapshots = {}
                head_snapshots = {}
                # La boucle tournait sans rien rapporter : impossible de dire
                # apres coup si 60 epochs suffisaient, si c etait trop, ou si
                # le pre-entrainement avait seulement commence a converger.
                # On garde donc sa precision, sur sa propre tache.
                pretrain_curve = []
                head_trainer, head_heads = head, []
                if args.phonology_pretrain:
                    head_trainer, head_heads = add_phonology_heads(
                        head, phonology_sizes, args.phonology,
                        args.clipnorm or None, args.label_smoothing)
                if args.pretrain_scaling != "none":
                    k = (args.pretrain_batch or args.batch) / args.batch
                    optimizer = head_trainer.optimizer
                    optimizer.learning_rate = float(optimizer.learning_rate) * k ** 0.5
                    if args.pretrain_scaling == "adam":
                        optimizer.beta_1 = 1 - k * (1 - optimizer.beta_1)
                        optimizer.beta_2 = 1 - k * (1 - optimizer.beta_2)
                        optimizer.epsilon = optimizer.epsilon / k ** 0.5
                    if seed_index == 0:
                        print(f"    Adam du pre-entrainement : lot "
                              f"{args.pretrain_batch or args.batch}, taux "
                              f"{float(optimizer.learning_rate):.2e}, beta1 "
                              f"{optimizer.beta_1:.3f}, beta2 {optimizer.beta_2:.4f}, "
                              f"epsilon {optimizer.epsilon:.1e}", flush=True)
                timing.update(prepare=0.0, wait=0.0, epochs=0)
                pretrain_started = time.perf_counter()
                pretrain_batches = prepared_epochs(
                    pretrain_x[keep], pretrain_y[keep], args.pretrain_epochs,
                    len(set(pretrain_y)), rng,
                    extra=([labels_[keep] for labels_ in pre_phonology]
                           if args.phonology_pretrain else None))
                fit_times = []
                for index, (px, py) in enumerate(pretrain_batches):
                    fit_started = time.perf_counter()
                    history = head_trainer.fit(px, py,
                                               batch_size=args.pretrain_batch or args.batch,
                                               epochs=1, verbose=0)
                    fit_times.append(time.perf_counter() - fit_started)
                    pretrain_curve.append(round(float(sign_accuracy(history)), 4))
                    # La courbe n etait ecrite qu a la fin : un run tue en
                    # cours de pre-entrainement ne laissait rien a lire. La
                    # moyenne de 10 epochs lisse le bruit d une epoch a l autre.
                    if seed_index == 0 and (index + 1) % 10 == 0:
                        print(f"      pre-entrainement e{index + 1}/{args.pretrain_epochs}"
                              f"  {pretrain_curve[-1]:.3f}  (moyenne e{index - 8}-"
                              f"{index + 1} : {np.mean(pretrain_curve[-10:]):.3f})",
                              flush=True)

                    # Poids figes aux points demandes. Les sondes partagent
                    # ainsi UNE trajectoire : des runs separes en auraient
                    # chacun une differente, et l ecart entre 120 et 240
                    # melangerait "plus d epochs" et "autre trajectoire".
                    if probes and (index + 1) in probes:
                        snapshots[index + 1] = [
                            layer.get_weights() for layer in head.layers[:-1]]
                        # Les tetes phonologiques du MEME instant : sans elles,
                        # l affinage depuis une sonde partait des tetes de la
                        # derniere epoch, accordees a un autre tronc.
                        head_snapshots[index + 1] = [h.get_weights() for h in head_heads]

                if len(fit_times) > 2 and seed_index == 0:
                    # Mediane hors premiere epoch (compilation XLA) : le temps
                    # du seul entrainement, a comparer au total par epoch.
                    print(f"    entrainement seul : {np.median(fit_times[1:]):.2f} s "
                          f"par epoch (mediane)", flush=True)
                if pretrain_curve and seed_index == 0 and timing["epochs"]:
                    total = time.perf_counter() - pretrain_started
                    n = timing["epochs"]
                    print(f"    duree par epoch : {total / n:.1f} s, dont preparation "
                          f"{timing['prepare'] / n:.1f} s (en parallele) et attente "
                          f"des donnees {timing['wait'] / n:.1f} s", flush=True)
                if pretrain_curve and seed_index == 0:
                    marks = [0, len(pretrain_curve) // 4,
                             len(pretrain_curve) // 2, len(pretrain_curve) - 1]
                    shown = "  ".join(
                        f"e{m + 1} {pretrain_curve[m]:.3f}"
                        for m in sorted(set(marks)))
                    print(f"    pre-entrainement ({args.pretrain_epochs} epochs,"
                          f" {len(set(pretrain_y))} gloses) : {shown}", flush=True)
                    pretrain_curves.append(pretrain_curve)

            if pretrain_now and cached is not None:
                # Les poids, et l etat du generateur a la fin du
                # pre-entrainement : l affinage tire ensuite les memes lots et
                # les memes augmentations qu apres un pre-entrainement fait ici.
                shared = {"final": cached["final"], "snapshots": cached["snapshots"],
                          "heads": cached.get("heads"),
                          "head_snapshots": cached.get("head_snapshots") or {}}
                rng.bit_generator.state = cached["rng"]
                cached_folds.append(fold_index)
                if seed_index == 0:
                    print(f"    pre-entrainement repris de {cache_path}", flush=True)
                    pretrain_curves.append(cached["curve"])
            elif pretrain_now:
                # Poids finaux mis de cote : avec --shared-pretrain les graines
                # suivantes repartent de la, sans refaire le pre-entrainement.
                shared = {
                    "final": [l.get_weights() for l in head.layers[:-1]],
                    "snapshots": {k: v for k, v in snapshots.items()},
                    # Les tetes phonologiques ont les memes valeurs pour tous
                    # les signes : elles passent a l affinage, contrairement a
                    # la tete du signe, dont les classes changent.
                    "heads": [h.get_weights() for h in head_heads] or None,
                    "head_snapshots": head_snapshots,
                }
                if args.pretrain_cache:
                    save_pretrain(cache_path, {
                        "fingerprint": fingerprint, "final": shared["final"],
                        "snapshots": shared["snapshots"], "heads": shared["heads"],
                        "head_snapshots": shared["head_snapshots"],
                        "rng": rng.bit_generator.state, "curve": pretrain_curve})

            if args.pretrain_cache and pretrain_x is not None:
                # Le pre-entrainement fait avancer l etat aleatoire de
                # TensorFlow (melange des lots dans fit), un cache repris non :
                # on le remet a la graine, des deux cotes, pour que l affinage
                # parte du meme etat. Sans --pretrain-cache, rien ne change.
                tf.keras.utils.set_random_seed(args.seed + fold_index * 100 + seed_index)

            # Un affinage par sonde, chacun repartant des poids figes a son
            # epoch. Sans sonde, une seule passe, depuis la fin du
            # pre-entrainement : exactement le comportement d avant.
            for probe in probe_list:
                if probe is None:
                    fresh = model
                else:
                    tf.keras.utils.set_random_seed(
                        args.seed + fold_index * 100 + seed_index)
                    fresh = build_model(len(glosses), args.units, feature_dim,
                                        args.cell, args.label_smoothing,
                                        args.project, raw_dim=raw_dim,
                                        readout=args.readout,
                                        clipnorm=args.clipnorm or None,
                                        layer_norm=args.layer_norm, **tcn_options)
                    if custom_head:
                        fresh = widen_head(fresh, args.head_units, args.head_dropout,
                                           args.label_smoothing, args.clipnorm or None)

                if pretrain_x is not None:
                    # Tout sauf la couche de sortie, dont le nombre de classes
                    # differe entre la tache de pre-entrainement et la cible.
                    source = (shared["snapshots"][probe] if probe is not None
                              else shared["final"])
                    for target, weights in zip(fresh.layers[:-1], source):
                        if weights:
                            target.set_weights(weights)

                # Avec --phonology on entraine `trainer`, qui partage ses
                # couches avec `fresh` : fresh.predict ci-dessous lit donc le
                # modele entraine, et ne rend que le signe.
                trainer = fresh
                if args.phonology:
                    trainer, heads = add_phonology_heads(
                        fresh, phonology_sizes, args.phonology,
                        args.clipnorm or None, args.label_smoothing)
                    head_source = shared.get("heads") if pretrain_x is not None else None
                    if probe is not None and shared.get("head_snapshots", {}).get(probe):
                        head_source = shared["head_snapshots"][probe]
                    if head_source:
                        for head_layer, weights in zip(heads, head_source):
                            head_layer.set_weights(weights)

                curve = (EpochRecord(test_y, fine_window, snapshot_list)
                         if light_curves else [])
                # Avec --bn-recalibration et des BatchNorm, chaque epoch est
                # notee deux fois (mesure faite : +0.1 point, du bruit ; elle
                # doublait presque la duree de l affinage) : telle
                # quelle, puis BatchNorm remesuree sans dropout sur les clips
                # de l epoch (augmentes, comme l entrainement : seul l effet du
                # dropout change). Les statistiques sont ensuite remises : les
                # poids et la suite du run sont ceux d un run sans la mesure.
                norms = (bn_probes(fresh) if args.bn_recalibration
                         and probe is probe_list[-1] else [])
                recal = []
                if args.batch_scaling != "none" and args.batch != args.scale_from:
                    scale_adam(trainer.optimizer, args.batch / args.scale_from,
                               args.batch_scaling)
                    if seed_index == 0 and probe is probe_list[-1]:
                        optimizer = trainer.optimizer
                        print(f"    Adam de l affinage : lot {args.batch}, taux "
                              f"{float(optimizer.learning_rate):.2e}, beta1 "
                              f"{optimizer.beta_1:.3f}, beta2 {optimizer.beta_2:.4f}, "
                              f"epsilon {optimizer.epsilon:.1e}", flush=True)
                base_lr = float(trainer.optimizer.learning_rate)
                fine_started = time.perf_counter()
                phases = {"entrainement": 0.0, "attente des morceaux": 0.0, "evaluation": 0.0}
                # Epoch preparee au fil de fit() (EpochChunks) des qu elle est
                # lue lot par lot ; la BatchNorm remesuree, elle, relit
                # l epoch entiere.
                for epoch_index, (batch_x, fit_y) in enumerate(prepared_epochs(
                        train_x, train_y, args.epochs, len(glosses), rng,
                        extra=train_phonology,
                        lazy=args.stream_fit and not norms)):
                    if args.lr_schedule != "constant":
                        trainer.optimizer.learning_rate = fine_tune_lr(
                            base_lr, epoch_index, args.epochs, args.lr_floor,
                            args.lr_schedule, args.lr_cycles, args.lr_cycle_start)
                    phase = time.perf_counter()
                    if args.stream_fit:
                        history = train_epoch(trainer, batch_x, fit_y, args.batch)
                    else:
                        history = trainer.fit(batch_x, fit_y, batch_size=args.batch,
                                              epochs=1, verbose=0)

                    phases["entrainement"] += time.perf_counter() - phase
                    phases["attente des morceaux"] += getattr(batch_x, "waited", 0.0)
                    phase = time.perf_counter()
                    # --eval-every : seules ces epochs servent a la mesure
                    # (instantanes, derniere, une sur N pour la courbe et le
                    # plateau) ; les autres n evaluent rien.
                    number = epoch_index + 1
                    evaluate = (args.eval_every == 1 or number % args.eval_every == 0
                                or number in snapshot_list or number == args.epochs)
                    probabilities = eval_x.predict(fresh) if evaluate else None
                    if evaluate and args.tta:
                        # L'entrainement traite deja le miroir comme preservant
                        # le label : moyenner avec lui est coherent.
                        probabilities = probabilities + mirror_x.predict(fresh)
                    phases["evaluation"] += time.perf_counter() - phase
                    curve.append(probabilities)
                    # L affinage ne disait rien avant la fin du fold : sur un
                    # grand vocabulaire, une demi-heure sans voir la courbe.
                    if (seed_index == 0 and probe is probe_list[-1] and evaluate
                            and (len(curve) % 5 == 0 or len(curve) == args.epochs)):
                        # Entrainement "augmente" : les clips de l epoch, tels
                        # que le modele les apprend (augmentation, dropout).
                        # "propre" : 3000 clips d entrainement sans l un ni
                        # l autre. Propre pres de 100 % : le modele memorise,
                        # la limite est l information ; nettement en dessous :
                        # il manque de capacite.
                        clean = np.mean(train_eval_x.predict(fresh)
                                        .argmax(axis=1) == train_eval_y)
                        print(f"      affinage e{len(curve)}/{args.epochs}  "
                              f"{np.mean(probabilities.argmax(axis=1) == test_y):.4f}   "
                              f"entrainement : augmente {sign_accuracy(history):.3f}, "
                              f"propre {clean:.3f}", flush=True)
                        memory_mark(f"fold {fold_index}, epochs jusqu a {len(curve)}",
                                    args.memory_trace)
                        if args.memory_trace:
                            # Temps par epoch de chaque phase, depuis la derniere mesure.
                            print("    [temps] " + ", ".join(
                                f"{name} {value / 5:.1f} s" for name, value in phases.items()),
                                flush=True)
                            phases.update({name: 0.0 for name in phases})

                    if norms:
                        saved = recalibrate_bn(norms, batch_x, args.batch)
                        recalibrated = eval_x.predict(fresh)
                        if args.tta:
                            recalibrated = recalibrated + mirror_x.predict(fresh)
                        restore_bn(norms, saved)
                        recal.append(recalibrated)

                if seed_index == 0 and probe is probe_list[-1]:
                    # Entrainement, evaluation et preparation compris : ce que
                    # coute une epoch d affinage, pour comparer les lots.
                    print(f"    affinage : {(time.perf_counter() - fine_started) / args.epochs:.1f} s "
                          f"par epoch (lot {args.batch})", flush=True)
                probe_curves[probe].append(curve)
                if norms:
                    recal_curves.append(recal)
                if pair_ids and probe is probe_list[-1]:
                    # Apres l affinage, et sur le generateur du fold : le
                    # modele et ses courbes sont ceux d un run sans eux.
                    started = time.perf_counter()
                    specialist_runs.append(train_pair_specialists(
                        fresh, train_x, train_y, eval_x, mirror_x, test_y, rng))
                    if seed_index == 0:
                        print(f"    {len(pair_ids)} specialistes de paires : "
                              f"{time.perf_counter() - started:.0f} s", flush=True)

            curves = probe_curves[probe_list[-1]]

        # Chaque sonde recoit la meme mesure : precision par epoch, graines
        # moyennees, puis moyenne des 30 dernieres.
        for probe in probe_list:
            group = probe_curves[probe]
            if light_curves:
                # Sans les epochs non evaluees (--eval-every).
                tail = [a for a in (group[0].accuracy[epoch] for epoch in fine_window)
                        if a is not None]
            else:
                tail = []
                for epoch in range(max(args.epochs - 30, 0), args.epochs):
                    summed = sum(c[epoch] for c in group)
                    tail.append(float((summed.argmax(axis=1) == test_y).mean()))
            probe_histories[probe].append(round(float(np.mean(tail)), 4))

        if probes:
            shown = "  ".join(
                f"{probe}e {probe_histories[probe][-1]:.4f}"
                for probe in probe_list)
            print(f"    sondes de pre-entrainement : {shown}", flush=True)

        # Precision par epoch, ensemble des graines moyenne.
        if light_curves:
            curve = [None if a is None else round(a, 4) for a in curves[0].accuracy]
        else:
            curve = []
            for epoch in range(args.epochs):
                summed = sum(c[epoch] for c in curves)
                curve.append(round(float((summed.argmax(axis=1) == test_y).mean()), 4))

        # Predictions HORS FOLD, moyennees sur les 30 dernieres epochs pour
        # correspondre a la metrique rapportee et non a une epoch unique.
        # Sans elles, aucune matrice de confusion n est possible : le modele
        # final a vu toutes les donnees, et l evaluer dessus cacherait
        # precisement les confusions qu on cherche.
        window = range(max(args.epochs - 30, 0), args.epochs)
        if light_curves:
            tail_probabilities = curves[0].window_sum / (len(curves) * curves[0].window_count)
        else:
            tail_probabilities = sum(sum(c[epoch] for c in curves) for epoch in window)
            tail_probabilities = tail_probabilities / (len(curves) * len(window))
        if snapshot_list:
            if light_curves:
                ensemble = curves[0].snapshot_sum
            else:
                ensemble = sum(c[e - 1] for c in curves for e in snapshot_list)
            snapshot_scores.append(round(float((ensemble.argmax(axis=1) == test_y).mean()), 4))
            print(f"    ensemble de {len(snapshot_list)} instantanes : "
                  f"{snapshot_scores[-1]:.4f}  (modele seul, plateau "
                  f"{np.mean([curve[e] for e in window if curve[e] is not None]):.4f})",
                  flush=True)

        out_of_fold.append({"labels": [int(y) for y in test_y],
                            **stored_probabilities(tail_probabilities,
                                                  top_k=args.oof_top_k)})
        if snapshot_list:
            # Les predictions de l ensemble d instantanes, celui que
            # train_final livre : sans elles, la matrice de confusion ne
            # pouvait porter que sur la moyenne des 30 dernieres epochs.
            out_of_fold[-1].update(stored_probabilities(
                ensemble / (len(curves) * len(snapshot_list)), "_snapshot_ensemble",
                args.oof_top_k))
            ensemble = None
        if recal_curves:
            recal_curve = []
            for epoch in range(args.epochs):
                summed = sum(c[epoch] for c in recal_curves)
                recal_curve.append(round(float((summed.argmax(axis=1) == test_y).mean()), 4))
            recal_histories.append(recal_curve)
            recal_tail = sum(sum(c[epoch] for c in recal_curves) for epoch in window)
            out_of_fold[-1].update(stored_probabilities(
                recal_tail / (len(recal_curves) * len(window)), "_bn_recalibrated",
                args.oof_top_k))
            print(f"    BatchNorm remesuree sans dropout : plateau "
                  f"{np.mean([recal_curve[e] for e in window]):.4f}  (telle quelle "
                  f"{np.mean([curve[e] for e in window]):.4f})", flush=True)

        if pair_ids:
            # Graines moyennees, comme les probabilites du modele.
            pair_p = {pair: np.mean([run[pair]["p"] for run in specialist_runs], axis=0)
                      for pair in pair_ids}

            def with_specialists(probabilities):
                """La decision du modele, sauf quand ses deux premiers choix
                sont exactement une paire : son specialiste tranche alors.
                Deux paires ne peuvent pas etre en tete toutes les deux."""
                decision = probabilities.argmax(axis=1)
                top = np.sort(np.argsort(probabilities, axis=1)[:, -2:], axis=1)
                hits = {}
                for (first, second), p in pair_p.items():
                    low, high = sorted((first, second))
                    hit = (top[:, 0] == low) & (top[:, 1] == high)
                    decision = np.where(hit, np.where(p >= 0.5, first, second), decision)
                    hits[(first, second)] = hit
                return decision, hits

            # Epoch par epoch, comme `curve` : le plateau des deux se compare
            # au fold pres. Le specialiste, lui, est le meme a chaque epoch.
            specialist_histories.append([
                round(float((with_specialists(sum(c[e] for c in curves))[0]
                             == test_y).mean()), 4) for e in range(args.epochs)])
            model_tail = tail_probabilities.argmax(axis=1)
            pair_tail, hits = with_specialists(tail_probabilities)
            report = {}
            for first, second in pair_ids:
                in_pair = np.isin(test_y, [first, second])
                truth = test_y[in_pair]
                p = pair_p[(first, second)]
                # Le choix du modele ENTRE les deux, que la paire soit en
                # tete ou non : ce que le specialiste doit battre.
                model_pair = np.where(tail_probabilities[:, first]
                                      >= tail_probabilities[:, second], first, second)
                curve_p = np.mean([run[(first, second)]["curve"]
                                   for run in specialist_runs], axis=0)
                hit = hits[(first, second)]
                report[f"{glosses[first]}/{glosses[second]}"] = {
                    "clips": int(in_pair.sum()),
                    "model_correct": int((model_pair[in_pair] == truth).sum()),
                    "specialist_correct": int((np.where(p >= 0.5, first, second)[in_pair]
                                               == truth).sum()),
                    "specialist_curve": [round(float((np.where(row >= 0.5, first, second)
                                                      == truth).mean()), 4)
                                         for row in curve_p] if in_pair.any() else [],
                    "train_curve": [round(float(v), 4) for v in np.mean(
                        [run[(first, second)]["train"] for run in specialist_runs], axis=0)],
                    "triggered": int(hit.sum()),
                    "fixed": int((hit & (model_tail != test_y) & (pair_tail == test_y)).sum()),
                    "broken": int((hit & (model_tail == test_y) & (pair_tail != test_y)).sum()),
                }
            pair_reports.append(report)
            out_of_fold[-1]["pair_specialist_p"] = {
                f"{glosses[a]}/{glosses[b]}": np.round(p, 5).tolist()
                for (a, b), p in pair_p.items()}
            shown = "  ".join(f"{name} {r['model_correct']}->{r['specialist_correct']}/"
                              f"{r['clips']}" for name, r in report.items())
            print(f"    specialistes : plateau "
                  f"{np.mean([curve[e] for e in window]):.4f} -> "
                  f"{np.mean([specialist_histories[-1][e] for e in window]):.4f}"
                  f"   paires (modele -> specialiste) : {shown}", flush=True)

        # Precision selon le NOMBRE de graines moyennees, sur la meme fenetre
        # de 30 epochs que la metrique rapportee. Les rendements de
        # l ensemble sont decroissants, et c est la seule facon de savoir ou
        # ils cessent de payer sans lancer un run par valeur.
        by_seed = []
        if light_curves:
            by_seed.append(round(float((curves[0].window_sum.argmax(axis=1)
                                        == test_y).mean()), 4))
        for count in range(1, len(curves) + 1) if not light_curves else ():
            partial = sum(sum(curves[k][epoch] for k in range(count))
                          for epoch in window)
            by_seed.append(round(float((partial.argmax(axis=1) == test_y).mean()), 4))
        seed_curves.append(by_seed)

        final = curve[-1]
        scores.append(final)
        histories.append(curve)

        # Resultat partiel sur le disque des maintenant. Un run de 2 h qui
        # n ecrit qu a la fin perd tout a la moindre interruption, et le fold
        # est l unite de travail naturelle : ce qui est fini est garde.
        partial = results_path_for(args.features_dir).replace(".json", f"{args.tag}.partial.json")
        tail_so_far = np.array([plateau_of(c) for c in histories])
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump({
                "folds_done": len(histories),
                "folds_run": sorted(only_folds) if only_folds
                             else list(range(1, len(histories) + 1)),
                "folds_total": args.folds,
                "per_fold": [float(x) for x in scores],
                "per_fold_plateau": [float(x) for x in tail_so_far],
                "plateau_mean": float(tail_so_far.mean()),
                "curves": histories,
                "by_seed_count": seed_curves,
            }, handle, ensure_ascii=False)

        print(f"  fold {fold_index}/{args.folds}  "
              f"train {len(train_x):>4}  test {len(test_x):>4}  "
              f"final {final:.4f}   (meilleur vu {max(a for a in curve if a is not None):.4f})",
              flush=True)

        # Le fold suivant allouait ses tableaux AVANT que ceux-ci ne soient
        # remplaces. A 1000 signes et 120 epochs, les probabilites par epoch
        # pesent ~2.9 Go : WSL a tue le processus (11.4 Go sur 12) au passage
        # au fold 2. On les libere ici, avec les clips du fold.
        curves = probe_curves = recal_curves = specialist_runs = None
        train_x = test_x = eval_x = mirror_x = tail_probabilities = None
        train_eval_x = None
        release_memory()
        memory_mark(f"fold {fold_index} : fin, tableaux liberes", args.memory_trace)

    scores = np.array(scores)
    # Moyenne de fin de plateau : lire une seule epoch fait dependre le
    # resultat de l'epoch sur laquelle on tombe (ecart de 2 points mesure).
    tail = np.array([plateau_of(c) for c in histories])
    print(f"\n{'=' * 60}")
    if seed_curves and len(seed_curves[0]) > 1:
        print("  apport de chaque graine (moyenne sur les folds)")
        columns = np.array(seed_curves)
        for count in range(columns.shape[1]):
            gain = (f"  {columns[:, count].mean() - columns[:, count - 1].mean():+.4f}"
                    if count else "")
            print(f"    {count + 1} graine(s) {columns[:, count].mean():.4f}{gain}")

    print(f"  accuracy (budget fixe, {args.epochs} epochs)")
    print(f"    plateau (30 dernieres) {tail.mean():.4f}  "
          f"ecart-type {tail.std():.4f}   <-- metrique retenue")
    print(f"    moyenne {scores.mean():.4f}  ecart-type {scores.std():.4f}")
    print(f"    folds   {', '.join(f'{s:.3f}' for s in scores)}")
    print(f"    hasard  {1 / len(glosses):.4f}")
    if snapshot_scores:
        print(f"    ensemble de {len(snapshot_list)} instantanes (epochs {snapshot_list}) "
              f"{np.mean(snapshot_scores):.4f}  ecart-type {np.std(snapshot_scores):.4f}  "
              f"folds {', '.join(f'{s:.3f}' for s in snapshot_scores)}")

    specialist_tail = None
    if specialist_histories:
        # Meme modele, meme fenetre : la difference est celle des seuls
        # specialistes, appariee fold par fold.
        specialist_tail = np.array([np.mean(c[-30:]) for c in specialist_histories])
        gains = specialist_tail - tail
        print(f"\n  specialistes de paires ({args.pair_epochs} epochs, taux {args.pair_lr:g})")
        print(f"    plateau {tail.mean():.4f} -> {specialist_tail.mean():.4f}  "
              f"({gains.mean() * 100:+.2f} points ; folds "
              f"{', '.join(f'{g * 100:+.2f}' for g in gains)})")
        for name in pair_reports[0]:
            rows = [r[name] for r in pair_reports]
            clips = sum(r["clips"] for r in rows)
            print(f"    {name:22s} entre les deux : modele "
                  f"{sum(r['model_correct'] for r in rows) / clips:.3f}, specialiste "
                  f"{sum(r['specialist_correct'] for r in rows) / clips:.3f}  ({clips} clips)"
                  f"   corriges {sum(r['fixed'] for r in rows)}, "
                  f"casses {sum(r['broken'] for r in rows)}")

    base = results_path_for(args.features_dir)
    out_path = base.replace(".json", args.tag + ".json") if args.tag else base
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "folds": args.folds,
                # A quels folds les scores correspondent. Sans cela, un
                # resultat --only-fold 5 serait indistinguable d un run a un
                # seul fold, et se fusionnerait n importe comment.
                "folds_run": sorted(only_folds) if only_folds
                             else list(range(1, len(histories) + 1)),
                "only_fold": args.only_fold,
                "epochs": args.epochs,
                "units": args.units,
                "project": args.project,
                "glosses": len(glosses),
                "sequences": len(records),
                "cell": args.cell,
                "device": device,
                "deterministic": bool(args.deterministic),
                "variants": args.variants,
                "velocity": bool(args.velocity),
                "no_z": bool(args.no_z),
                "depth_proxy": bool(args.depth_proxy),
                "rich": bool(args.rich),
                "label_smoothing": args.label_smoothing,
                "smoothing_twins": args.smoothing_twins,
                "tta": bool(args.tta),
                "seeds": args.seeds,
                "pretrain_vocab": args.pretrain_vocab,
                # Sans ces deux champs, un resultat ASL Citizen et un resultat
                # WLASL se ressembleraient au point d etre cites l un pour
                # l autre dans une fiche de modele.
                "features_dir": os.path.relpath(args.features_dir or FEATURES_DIR),
                "selection": ("rang ASL-LEX" if any(r.get("rank") is not None
                                                    for r in records)
                              else "nombre de clips"),
                "pretrain_variants": args.pretrain_variants or args.variants,
                "gate_pretrain": args.gate_pretrain,
                "pretrain_epochs": args.pretrain_epochs,
                "shared_pretrain": args.shared_pretrain,
                "seed": args.seed,
                "readout": args.readout,
                "clipnorm": args.clipnorm or None,
                "layer_norm": args.layer_norm,
                "tcn_norm": args.tcn_norm,
                "tcn_kernel": args.tcn_kernel,
                "tcn_spatial_dropout": args.tcn_spatial_dropout,
                "tcn_dropout_end": args.tcn_dropout_end,
                "gcn_channels": args.gcn_channels if args.cell == "stgcn" else None,
                "gcn_strides": args.gcn_strides if args.cell == "stgcn" else None,
                "gcn_adaptive": args.gcn_adaptive if args.cell == "stgcn" else None,
                "gcn_dropout": args.gcn_dropout if args.cell == "stgcn" else None,
                "gcn_inputs": args.gcn_inputs if args.cell == "stgcn" else None,
                "gcn_derived": args.gcn_derived if args.cell == "stgcn" else None,
                "gcn_precision": args.gcn_precision if args.cell == "stgcn" else None,
                "eval_every": args.eval_every,
                "spatial_aug": args.spatial_aug or None,
                "pretrain_batch": args.pretrain_batch or args.batch,
                "pretrain_scaling": args.pretrain_scaling,
                "fast_prep": args.fast_prep,
                "head_units": args.head_units,
                "head_dropout": args.head_dropout,
                "batch": args.batch,
                "stream_fit": args.stream_fit,
                "batch_scaling": args.batch_scaling if args.batch != args.scale_from else None,
                "lr_schedule": args.lr_schedule,
                "lr_floor": args.lr_floor if args.lr_schedule != "constant" else None,
                "lr_cycles": args.lr_cycles if args.lr_schedule == "cyclic" else None,
                "lr_cycle_start": (args.lr_cycle_start if args.lr_schedule == "cyclic"
                                   else None),
                # Precision de l ensemble des instantanes (moyenne de leurs
                # probabilites), fold par fold : ce que livre train_final.
                "snapshot_epochs": snapshot_list or None,
                "per_fold_snapshot_ensemble": snapshot_scores or None,
                "snapshot_ensemble_mean": (float(np.mean(snapshot_scores))
                                           if snapshot_scores else None),
                # Meme modele, memes poids, BatchNorm remesuree sans dropout
                # avant chaque evaluation (bn_probes). None sans BatchNorm.
                "curves_bn_recalibrated": recal_histories or None,
                # Meme modele, decision du specialiste quand les deux premiers
                # choix sont sa paire (build_pair_specialist).
                "pair_specialists": ([f"{glosses[a]}/{glosses[b]}" for a, b in pair_ids]
                                     or None),
                "pair_epochs": args.pair_epochs if pair_ids else None,
                "pair_lr": args.pair_lr if pair_ids else None,
                "curves_specialists": specialist_histories or None,
                "per_fold_plateau_specialists": ([float(x) for x in specialist_tail]
                                                 if specialist_tail is not None else None),
                "plateau_mean_specialists": (float(specialist_tail.mean())
                                             if specialist_tail is not None else None),
                "pair_reports": pair_reports or None,
                "phonology": args.phonology or None,
                "phonology_pretrain": args.phonology_pretrain,
                "phonology_set": args.phonology_set if args.phonology else None,
                "phonology_components": ({c: n for c, n in zip(components, phonology_sizes)}
                                         if phonology_sizes else None),
                "pretrain_cache": args.pretrain_cache or None,
                "pretrain_cached_folds": sorted(set(cached_folds)),
                "vocab": args.vocab,
                "confidence": args.confidence,
                "symmetry": args.symmetry,
                "handshape": args.handshape,
                "tip_confidence": args.tip_confidence,
                "handshape_full": args.handshape_full,
                "face": args.face,
                "interpolate": args.interpolate,
                "smooth": args.smooth,
                "hand_dropout": args.hand_dropout,
                "gate": args.gate,
                "gate_soft": args.gate_soft,
                "gate_inside": args.gate_inside,
                "gate_conflict": args.gate_conflict,
                "max_per_class": args.max_per_class,
                "max_train_signers": args.max_train_signers,
                "units": args.units,
                "project": args.project,
                "plateau_mean": float(tail.mean()),
                "plateau_std": float(tail.std()),
                # Le plateau PAR FOLD, et pas seulement sa moyenne : sans lui,
                # un test apparie entre deux runs doit se rabattre sur
                # per_fold, qui est la DERNIERE epoque. Les deux metriques
                # peuvent differer de plus d un point et meme s inverser.
                "per_fold_plateau": [float(x) for x in tail],
                "mean": float(scores.mean()),
                "std": float(scores.std()),
                # Derniere epoque, conservee pour l historique : ce n est
                # PAS la metrique de reference, qui est per_fold_plateau.
                "per_fold": [float(s) for s in scores],
                "curves": histories,
                "out_of_fold": out_of_fold,
                "by_seed_count": seed_curves,
                "pretrain_curves": pretrain_curves,
                "pretrain_probes": {str(k): v for k, v in probe_histories.items()
                                    if k is not None},
                "classes": glosses,
            },
            handle, ensure_ascii=False, indent=1, default=json_default,
        )
    print(f"\n  resultats : {out_path}")
    leftover = results_path_for(args.features_dir).replace(".json", f"{args.tag}.partial.json")
    if os.path.exists(leftover):
        os.remove(leftover)


if __name__ == "__main__":
    main()
