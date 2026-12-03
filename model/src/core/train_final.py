"""Entraine le modele final sur TOUTES les sequences et le sauvegarde.

train_kfold.py mesure la precision attendue mais ne garde aucun poids : son
role est d'estimer, pas de produire un modele. L'estimation faite, on
reentraine sur l'ensemble des donnees — garder un fold de cote ne servirait
qu'a repeter une mesure deja obtenue, en se privant de 20% des exemples.

Par defaut, la recette TCN d ASL Citizen, mesuree a 0.8864 +- 0.0102 en
validation croisee par signeur (models/aslc_kfold_tcn_xla_5fold.json,
docs/ASL_CITIZEN.md section 9) :

  --cell tcn --units 128 --readout attention --tcn-norm batch
  --tcn-spatial-dropout --phonology 0.3 --phonology-pretrain
  --pretrain-epochs 150 --pretrain-batch 128 --pretrain-scaling adam
  --fast-prep --epochs 40, sans --deterministic (XLA)

Les tetes phonologiques ne servent qu a l entrainement : les fichiers
sauvegardes ne rendent que le signe, comme ceux du GRU.

Le modele a 1000 signes (docs/ASL_CITIZEN.md section 12), mesure a
0.7931 +- 0.0232 en ensemble de 5 instantanes sur 5 folds par signeur
(models/aslc_kfold_tcn1000_u256_fine_5fold.json, cite par son resume sans les
probabilites par clip) :

  --vocab 1000 --features-dir data/asl_citizen/features_v2 --units 256
  --head-units 512 --phonology-set fine --pretrain-vocab 0 --epochs 120
  --lr-schedule cyclic --lr-cycles 5 --lr-cycle-start 60 --snapshots 5
  --seeds 1 --no-bn-recalibration
  --kfold models/aslc_kfold_tcn1000_u256_fine_5fold.summary.json

Il ecrit aslc_tcn1000_rtmpose_* : le vocabulaire est dans le nom, pour ne pas
ecraser le modele a 100 signes.

Historique : le modele WLASL livre suivait la configuration mesuree a
0.7413 +- 0.0380 en validation croisee par signeur, soit 37x le hasard :

  --features-dir data/wlasl/features_rtm_all   RTMPose en mode BRUT
  --variants dominant        une variante de signe par glose (+5.6)
  --rich                     23 scalaires derives de x,y (+5.9)
  --confidence               la confiance de chaque main, en continu (+1.6)
  --handshape-full           26 scalaires de configuration de main
  --project 48               projection lineaire avant le GRU (+4.7)
  --gate 0.7 --gate-inside 0.5 --gate-conflict
  --pretrain-vocab 300 --pretrain-epochs 120 --pretrain-variants all
  --seeds 5 --snapshots 5    25 modeles dans l ensemble

Deux points ou ce script peut silencieusement cesser de correspondre a la
mesure, et les deux ont deja coute cher dans ce projet :

1. LE FILTRAGE. features_rtm_all est extrait en mode BRUT : les deux mains
   sont toujours ecrites, drapeaux a 1, et c est gate_hands() qui ecarte
   ensuite. Le modele n a donc jamais vu de features non filtrees, et la
   demo doit appliquer le MEME gate_hands avec les MEMES parametres — pas
   le filtrage interne de l extracteur, dont la regle de conflit differe
   (distance au poignet contre confiance la plus faible).

2. LE VOCABULAIRE. features_rtm_all contient 300 gloses. Sans --vocab-from,
   les 50 cibles seraient les 50 plus fournies de ces 300, soit un AUTRE
   ensemble que celui mesure, et le chiffre de la fiche ne decrirait plus
   ce modele.

Pas de --no-z : RTMPose ne rend que x,y, il n y a pas de profondeur a
retirer.

La TTA (moyenne avec l'image miroir) est appliquee a l'inference, dans la
demo : elle ne change rien a l'entrainement.

Attention : le score inscrit dans la fiche vient du k-fold, PAS de ce
modele. Un modele evalue sur ses propres donnees d'entrainement afficherait
un chiffre sans signification (0.815 contre 0.37 reels, mesure plus tot).
"""

import argparse
import collections
import concurrent.futures
import datetime
import json
import os

import glob

import numpy as np
import tensorflow as tf

from train_kfold import (
    MAX_LEN,
    PHONOLOGY_SETS,
    EpochChunks,
    Layout,
    add_handshape,
    add_phonology_heads,
    add_rich_features,
    augment_batch,
    augment_batch_fast,
    bn_probes,
    build_model,
    cached_sequences,
    drop_z_indices,
    fine_tune_lr,
    gate_hands,
    compute_device,
    load_sequences,
    pad_sequence,
    phonology_table,
    recalibrate_bn,
    release_memory,
    restore_bn,
    sign_accuracy,
    snapshot_epochs,
    top_glosses,
    train_epoch,
    widen_head,
)

# Comme train_kfold : 16 morceaux fixes, le nombre de fils ne change que la
# vitesse, pas les tirages.
PREP_CHUNKS = 16


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
META_PATH = os.path.join(MODELS_DIR, "wlasl", "wlasl_gru.meta.json")
# La configuration exacte de ce script — pile complete ET opposition du pouce
# — n a jamais ete mesuree en k-fold. On cite donc la mesure la PLUS PROCHE,
# la pile complete sans l opposition, et on dit dans la fiche ce qui manque.
# Citer wlasl_kfold_shape8 (0.5998) serait pire : c est l opposition SANS la
# pile, donc une sous-estimation d environ 8 points.
KFOLD_PATH = os.path.join(MODELS_DIR, "wlasl", "wlasl_kfold_best_4folds.json")
# La recette TCN (section 9 de docs/ASL_CITIZEN.md), relancee avec
# --bn-recalibration : le meme run note chaque epoch telle quelle (0.8878) et
# BatchNorm remesuree (0.8889), donc il sert de reference avec ou sans. Le
# premier run de la recette, 0.8864, est aslc_kfold_tcn_xla_5fold.json ; le
# GRU de reference, 0.8610, aslc_kfold_baseline.json : --kfold pour les citer.
ASLC_KFOLD_PATH = os.path.join(MODELS_DIR, "aslc_kfold_tcn_recal.json")
KFOLD_CAVEAT = (
    "mesure sur 4 des 5 folds, au MEME pre-entrainement que ce modele "
    "(300 gloses, 120 epochs) mais a 3 graines au lieu de 5. Le fold 5 a ete "
    "tue par un redemarrage Windows et n a pas ete repris ; c etait le fold "
    "le plus facile du run de reference (0.794 contre une moyenne de 0.728 "
    "sur les quatre autres), donc le chiffre a 5 folds serait plutot "
    "au-dessus. Expedier a 5 graines plutot que 3 va aussi dans ce sens : "
    "l ensemble reduit la variance, donc le vrai modele est un peu meilleur "
    "que ce qui est annonce ici. Gain mesure du pre-entrainement elargi : "
    "+0.0341, t=3.20, 3 folds sur 4."
)


def stored_facts(features_dir):
    """Ce que les clips disent de leur extraction, verifie sur tout le dossier.

    La demo applique ce qui est ecrit dans la fiche : base de temps, duree
    d enregistrement, detecteur. Ces faits sont LUS dans les clips, pas
    supposes, et un dossier qui melange deux reponses est refuse — un modele
    entraine a moitie sur CUDA et a moitie sur TensorRT n aurait pas de bon
    reglage de demo.
    """
    detectors, timed, every = set(), set(), set()
    for path in glob.glob(os.path.join(features_dir, "*.npz")):
        data = np.load(path, allow_pickle=True)
        detectors.add(str(data["detector"]) if "detector" in data.files else "cuda")
        timed.add("stamps" in data.files)
        # features_v2 cherche la personne 1 frame sur 5 et garde sa boite
        # entre deux ; la demo doit faire pareil. Absent : a chaque frame.
        every.add(int(data["detect_every"]) if "detect_every" in data.files else 1)
    if len(detectors) > 1 or len(timed) > 1 or len(every) > 1:
        raise SystemExit(f"{features_dir} melange des extractions : "
                         f"detecteurs {sorted(detectors)}, horodatages {sorted(timed)}, "
                         f"detection toutes les {sorted(every)} frames")
    centred = timed.pop() if timed else False
    return {
        "detector": detectors.pop() if detectors else "cuda",
        "detect_every": every.pop() if every else 1,
        "timebase": centred,
        # 4 s pour laisser a l utilisateur le temps de commencer : la fenetre
        # de 80 frames est ensuite centree sur son signe, ou qu il tombe.
        "record_seconds": 4.0 if centred else 2.8,
    }


def extraction_threshold(features_dir):
    """Le seuil avec lequel le dossier a ete extrait, lu dans les npz.

    Il n est pas egal a --gate : en mode brut l extraction n ecarte rien,
    mais elle calcule quand meme le drapeau de conflit, et elle le fait a CE
    seuil. La demo doit rejouer le conflit a la meme valeur, faute de quoi
    elle marquerait des conflits sur d autres frames qu a l entrainement.
    """
    values = set()
    for path in sorted(glob.glob(os.path.join(features_dir, "*.npz")))[:50]:
        data = np.load(path, allow_pickle=True)
        if "hand_threshold" in data.files:
            values.add(round(float(data["hand_threshold"]), 4))
    if len(values) > 1:
        raise SystemExit(
            f"{features_dir} melange plusieurs seuils d extraction : "
            f"{sorted(values)}. Reextraire avant d entrainer.")
    return values.pop() if values else None


def dataset_of(features_dir):
    """'aslc' pour ASL Citizen, 'wlasl' sinon : le prefixe des fichiers."""
    return "aslc" if "asl_citizen" in os.path.normpath(features_dir) else "wlasl"


def model_path(seed_index, extractor="rtmpose", snapshot=None, dataset="wlasl",
               cell="gru"):
    """Un nom par jeu de donnees, architecture, extracteur, graine et instantane.

    Les configurations ecrivaient au MEME chemin, et comme *.keras est ignore
    par git, entrainer l une ecrasait definitivement les poids de l autre.
    C est arrive une fois entre extracteurs ; sans le prefixe de jeu de
    donnees, le premier entrainement sur ASL Citizen aurait efface les 25
    modeles WLASL que la demo sert. L architecture en fait partie : le
    premier TCN aurait ecrase le GRU que le serveur de l app sert.
    """
    suffix = "" if extractor == "mediapipe" else f"_{extractor}"
    mark = "" if snapshot is None else f"_k{snapshot}"
    return os.path.join(dataset_dir(dataset),
                        f"{dataset}_{cell}{suffix}_s{seed_index}{mark}.keras")


def meta_path(extractor="rtmpose", dataset="wlasl", cell="gru"):
    suffix = "" if extractor == "mediapipe" else f"_{extractor}"
    return os.path.join(dataset_dir(dataset), f"{dataset}_{cell}{suffix}.meta.json")


def dataset_dir(dataset):
    """ASL Citizen, la phase en cours, a la racine de models/ ; WLASL, close,
    dans models/wlasl/ avec ses resultats."""
    return MODELS_DIR if dataset == "aslc" else os.path.join(MODELS_DIR, "wlasl")


def model_name(dataset, cell, vocab):
    """Le nom des fichiers : l architecture, et la taille du vocabulaire des
    qu elle n est pas celle d origine (100 signes ASL Citizen).

    Sans elle, le modele a 1000 signes aurait ecrit aslc_tcn_rtmpose_s0_k*,
    c est-a-dire par-dessus les poids du modele a 100 signes : exactement la
    perte que model_path decrit.
    """
    return cell if dataset != "aslc" or vocab == 100 else f"{cell}{vocab}"


def custom_head(args):
    """Une autre tete que celle de build_model (Dense 128, dropout 0.5)."""
    return args.head_units != 128 or args.head_dropout != 0.5


# Les instantanes (snapshot_epochs, importe de train_kfold) : PAR POSITION,
# jamais par score, puisqu il n y a ici aucun ensemble de validation. Taux
# constant : repartis sur les 30 dernieres epochs (section 7.8 de WLASL.md) ;
# taux cyclique : la fin de chaque cycle, la ou le k-fold les a mesures.


def train_one(seed, features, labels, num_classes, args, pretrain=None,
              keep_columns=None, layout=None, on_snapshot=None,
              phonology=None):
    """features arrive en colonnes BRUTES (104 + queue), deja filtrees.

    Le retrait de la profondeur se fait JUSTE avant le modele : mirror(),
    appele par augment_batch(), code en dur les indices des deux mains, des
    drapeaux et de la pose sur la disposition complete. Couper d'abord
    decale tout et leve une erreur de forme — exactement l'erreur deja
    corrigee dans train_kfold.py, puis reintroduite ici.

    on_snapshot(index, model) est appele aux epochs rendues par
    snapshot_epochs ; c est l appelant qui decide quoi en faire.

    phonology : (tailles des composantes, etiquettes de la cible, etiquettes
    de l echafaudage), ou None. Les tetes s entrainent avec le modele et
    passent du pre-entrainement a l affinage, mais `model`, celui qu on
    sauvegarde, ne rend que le signe.

    Memes accelerations que train_kfold (docs/ASL_CITIZEN.md section 10) :
    XLA des que --deterministic est absent, lot du pre-entrainement et Adam
    adapte par la regle de Malladi, preparation en morceaux sur plusieurs
    fils, et chaque epoch preparee pendant que le GPU entraine la precedente.
    """
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    pool = (concurrent.futures.ThreadPoolExecutor(max_workers=args.prep_threads)
            if args.fast_prep else None)

    width = 26 if args.handshape_full else 8

    def to_model(batch):
        # Les features derivees se calculent sur la disposition COMPLETE
        # (indices des mains et de la pose codes en dur), donc avant la
        # selection de colonnes.
        # MEME ORDRE que train_kfold.to_model : d abord les 23 scalaires
        # derives, ensuite la configuration de main. Un ordre different
        # donnerait au modele les bonnes valeurs dans les mauvaises colonnes,
        # sans erreur de forme pour le signaler.
        pieces = []
        if args.rich:
            pieces.append(add_rich_features(batch, layout)[:, :, -23:])
        if args.handshape or args.handshape_full:
            pieces.append(add_handshape(batch, layout,
                                        full=args.handshape_full)[:, :, -width:])

        if keep_columns is not None:
            batch = batch[:, :, keep_columns]

        if pieces:
            batch = np.concatenate([batch] + pieces, axis=-1)

        return batch

    feature_dim = ((len(keep_columns) if keep_columns is not None
                    else features.shape[2])
                   + (23 if args.rich else 0)
                   + (width if (args.handshape or args.handshape_full) else 0))

    def epochs(x, y, count, classes, extra=None, lazy=False):
        """Les `count` epochs : melange, augmentation, colonnes du modele.

        Comme prepared_epochs dans train_kfold : avec --fast-prep, 16
        morceaux prepares par plusieurs fils (augment_batch_fast, sans boucle
        Python), une graine par morceau tiree de rng ; et l epoch suivante
        est preparee pendant que le GPU entraine celle-ci.

        lazy : l epoch est un EpochChunks, chaque morceau calcule quand fit()
        y arrive et oublie ensuite (train_epoch). A 1000 signes une epoch
        entiere pese 1.5 Go, deux avec celle preparee d avance, et fit() en
        faisait une copie de plus : c est ce qui faisait passer le k-fold en
        swap avant qu il adopte ce mode.
        """
        def prepare():
            order = rng.permutation(len(x))
            if args.fast_prep:
                seeds = rng.integers(0, 2 ** 63, size=PREP_CHUNKS)
                parts = np.array_split(order, PREP_CHUNKS)

                def piece(i):
                    return to_model(augment_batch_fast(
                        x[parts[i]], np.random.default_rng(seeds[i]), layout)
                                    ).astype(np.float32, copy=False)

                if lazy:
                    batch = EpochChunks([len(p) for p in parts], piece, pool)
                else:
                    batch = np.concatenate(list(pool.map(piece, range(PREP_CHUNKS))))
            else:
                batch = to_model(augment_batch(x[order], rng, layout))
            target = y[order]
            if args.label_smoothing > 0:
                target = tf.keras.utils.to_categorical(target, classes)
            if extra is not None:
                target = [target] + [labels_[order] for labels_ in extra]
            return batch, target

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ahead:
            pending = ahead.submit(prepare) if count else None
            for index in range(count):
                ready = pending.result()
                pending = ahead.submit(prepare) if index + 1 < count else None
                yield ready

    # raw_dim : les colonnes brutes, que le ST-GCN lit comme des articulations.
    raw_dim = len(keep_columns) if keep_columns is not None else features.shape[2]
    options = dict(raw_dim=raw_dim, readout=args.readout, layer_norm=args.layer_norm,
                   tcn_norm=args.tcn_norm, tcn_kernel=args.tcn_kernel,
                   tcn_spatial_dropout=args.tcn_spatial_dropout,
                   tcn_dropout_end=args.tcn_dropout_end)
    model = build_model(num_classes, args.units, feature_dim,
                        args.cell, args.label_smoothing, args.project, **options)
    if custom_head(args):
        # Meme tete que le k-fold (widen_head) : a 1000 signes, Dense 512.
        model = widen_head(model, args.head_units, args.head_dropout,
                           args.label_smoothing)

    sizes, target_phonology, pretrain_phonology = phonology or (None, None, None)
    pretrained_heads = None

    if pretrain is not None:
        pre_x, pre_y, pre_classes = pretrain
        head = build_model(pre_classes, args.units, feature_dim,
                           args.cell, args.label_smoothing, args.project, **options)
        head_trainer, head_heads = head, []
        if phonology is not None and args.phonology_pretrain:
            head_trainer, head_heads = add_phonology_heads(
                head, sizes, args.phonology, None, args.label_smoothing)

        pretrain_batch = args.pretrain_batch or args.batch
        if args.pretrain_scaling != "none":
            # Regle de la racine carree (Malladi et al., NeurIPS 2022), comme
            # train_kfold : taux x racine(k), 1-beta1 et 1-beta2 x k,
            # epsilon / racine(k), k = lot du pre-entrainement / --batch.
            k = pretrain_batch / args.batch
            optimizer = head_trainer.optimizer
            optimizer.learning_rate = float(optimizer.learning_rate) * k ** 0.5
            if args.pretrain_scaling == "adam":
                optimizer.beta_1 = 1 - k * (1 - optimizer.beta_1)
                optimizer.beta_2 = 1 - k * (1 - optimizer.beta_2)
                optimizer.epsilon = optimizer.epsilon / k ** 0.5
            print(f"    Adam du pre-entrainement : lot {pretrain_batch}, taux "
                  f"{float(optimizer.learning_rate):.2e}, beta1 {optimizer.beta_1:.3f}, "
                  f"beta2 {optimizer.beta_2:.4f}, epsilon {optimizer.epsilon:.1e}",
                  flush=True)

        extra = (pretrain_phonology if phonology is not None
                 and args.phonology_pretrain else None)
        for index, (batch, target) in enumerate(
                epochs(pre_x, pre_y, args.pretrain_epochs, pre_classes, extra)):
            history = head_trainer.fit(batch, target, batch_size=pretrain_batch,
                                       epochs=1, verbose=0)
            accuracy = sign_accuracy(history)
            if (index + 1) % 10 == 0:
                print(f"    pre-entrainement {index + 1}/"
                      f"{args.pretrain_epochs}  acc {accuracy:.3f}", flush=True)
            # Le fold 5 de la baseline ASL Citizen est reste au hasard pendant
            # tout son pre-entrainement (0.004 a e60, pour 0.72-0.76 ailleurs),
            # et l affinage qui en partait predisait une seule classe. Un
            # modele livre dans cet etat ne reconnaitrait rien : on s arrete
            # des que c est visible plutot qu apres une heure de calcul.
            if index + 1 == 10 and accuracy < 5.0 / pre_classes:
                raise SystemExit(
                    f"pre-entrainement effondre (acc {accuracy:.4f} a 10 "
                    f"epochs, hasard {1 / pre_classes:.4f}) : le GRU s est "
                    f"sature, voir build_model. Relancer avec une autre --seed, "
                    f"ou --layer-norm.")

        # Tout sauf la couche de sortie, dont le nombre de classes differe.
        for target_layer, source_layer in zip(model.layers[:-1], head.layers[:-1]):
            if source_layer.get_weights():
                target_layer.set_weights(source_layer.get_weights())
        # Les tetes phonologiques ont les memes valeurs pour tous les signes :
        # elles passent a l affinage, contrairement a la tete du signe.
        pretrained_heads = [h.get_weights() for h in head_heads] or None

    # On entraine `trainer` ; il partage ses couches avec `model`, qu on
    # sauvegarde, et qui ne rend que le signe.
    trainer = model
    if phonology is not None:
        trainer, heads = add_phonology_heads(model, sizes, args.phonology, None,
                                             args.label_smoothing)
        for head_layer, weights in zip(heads, pretrained_heads or []):
            head_layer.set_weights(weights)

    marks = snapshot_epochs(args.epochs, args.snapshots, args.lr_schedule,
                            args.lr_cycles, args.lr_cycle_start)
    # Vide sans BatchNorm (GRU, ou TCN sans --tcn-norm batch).
    norms = bn_probes(model) if args.bn_recalibration else []
    # Epoch preparee au fil de l entrainement, comme le k-fold mesure
    # (--stream-fit) ; la BatchNorm remesuree, elle, relit l epoch entiere.
    lazy = bool(args.fast_prep and not norms)
    base_lr = float(trainer.optimizer.learning_rate)

    for epoch, (batch, target) in enumerate(
            epochs(features, labels, args.epochs, num_classes, target_phonology,
                   lazy=lazy)):
        if args.lr_schedule != "constant":
            trainer.optimizer.learning_rate = fine_tune_lr(
                base_lr, epoch, args.epochs, args.lr_floor, args.lr_schedule,
                args.lr_cycles, args.lr_cycle_start)
        if lazy:
            history = train_epoch(trainer, batch, target, args.batch)
        else:
            history = trainer.fit(batch, target, batch_size=args.batch,
                                  epochs=1, verbose=0)

        if (epoch + 1) in marks and on_snapshot is not None:
            # Exactement la mesure du k-fold (--bn-recalibration) : les
            # statistiques remesurees sur les clips augmentes de cette epoch,
            # sans dropout, le temps de sauvegarder ; puis remises, pour que
            # la suite de l entrainement soit celle d un run sans elles.
            saved_stats = recalibrate_bn(norms, batch, args.batch) if norms else None
            on_snapshot(marks.index(epoch + 1), model, epoch + 1)
            if saved_stats is not None:
                restore_bn(norms, saved_stats)

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            print(f"    epoch {epoch + 1}/{args.epochs}  "
                  f"train_acc {sign_accuracy(history):.3f}", flush=True)

    if pool is not None:
        pool.shutdown()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40,
                        help="affinage ; 40 comme le k-fold de la recette (le "
                             "plateau est atteint vers 20)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--units", type=int, default=128)
    parser.add_argument("--deterministic", action="store_true",
                        help="calcul reproductible au bit pres (GPU) ; sans "
                             "lui, --only-fold ne reproduit plus un fold "
                             "interrompu sur GPU")
    parser.add_argument("--cell", default="tcn",
                        choices=("gru", "lstm", "stack", "tcn", "stgcn"),
                        help="architecture ; voir build_model dans train_kfold")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vocab", type=int, default=100,
                        help="les N premiers signes par rang ASL-LEX (ASL "
                             "Citizen), ou les N plus fournis (WLASL)")
    parser.add_argument("--variants", default="all",
                        help="WLASL seulement : ASL Citizen numerote deja ses "
                             "variantes (CANDY1, CANDY2), chacune sa classe")
    parser.add_argument("--features-dir",
                        default=os.path.join(PROJECT_ROOT, "data", "asl_citizen",
                                             "features"),
                        help="dossier de features ; par defaut ASL Citizen")
    parser.add_argument("--vocab-from", default=None,
                        help="dossier dont on reprend les N gloses cibles "
                             "(WLASL : data/wlasl/features). Inutile pour ASL "
                             "Citizen, ou le rang est dans chaque clip.")
    parser.add_argument("--kfold", default=None,
                        help="resultat k-fold a citer dans la fiche. Refuse "
                             "s il a ete mesure sur un autre dossier de "
                             "features. Sans lui, la fiche dit que la "
                             "precision n est pas encore mesuree.")
    parser.add_argument("--handshape", action="store_true", default=True,
                        help="8 scalaires d opposition du pouce")
    parser.add_argument("--handshape-full", action="store_true", default=True,
                        help="26 scalaires de configuration de main "
                             "(remplace les 8)")
    parser.add_argument("--confidence", action="store_true", default=True,
                        help="confiance de chaque main en valeur continue")
    parser.add_argument("--no-z", action="store_true", default=False,
                        help="MediaPipe seulement : RTMPose n a pas de z")
    parser.add_argument("--rich", action="store_true", default=True,
                        help="23 scalaires derives de x,y")
    parser.add_argument("--project", type=int, default=48,
                        help="projection lineaire avant le GRU : 48 params "
                             "par dimension au lieu de 576 (+4.7 points)")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--snapshots", type=int, default=5,
                        help="poids figes par graine, repartis sur les 30 "
                             "dernieres epochs. Gratuits a l entrainement.")
    parser.add_argument("--gate", type=float, default=0.7,
                        help="confiance minimale d une main. features_rtm_all "
                             "etant extrait en mode brut, c est ICI que le "
                             "filtrage a lieu, pas a l extraction.")
    parser.add_argument("--gate-inside", type=float, default=0.5,
                        help="part minimale des points de main dans l image")
    parser.add_argument("--gate-conflict", action="store_true", default=True,
                        help="ecarter la main inventee quand les deux jeux de "
                             "points tombent sur la meme main")
    parser.add_argument("--gate-soft", action="store_true", default=False,
                        help="garder les coordonnees, ne baisser que le "
                             "drapeau (mesure moins bon que le filtrage dur)")
    parser.add_argument("--pretrain-vocab", type=int, default=400,
                        help="les N premiers signes, cible comprise : rangs "
                             "1 a 400 pour ASL Citizen")
    parser.add_argument("--pretrain-epochs", type=int, default=150,
                        help="150 pour la recette TCN, 60 pour le GRU de "
                             "reference ; le modele WLASL livre en avait 120")
    parser.add_argument("--gate-pretrain", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="filtrer l echafaudage comme la cible. Oui pour la "
                             "baseline ASL Citizen : non filtrees, 6%% de ses "
                             "frames portent des mains repliees aux coordonnees "
                             "absurdes. Le modele WLASL livre etait entraine "
                             "sans (--no-gate-pretrain).")
    parser.add_argument("--readout", default="attention",
                        choices=("last", "mean", "attention"),
                        help="comment le GRU rend sa reponse. 'attention' pour "
                             "ASL Citizen : l etat final y arrive apres ~18 "
                             "frames de repos et ne sort pas du hasard. Le "
                             "modele WLASL livre utilisait 'last'.")
    parser.add_argument("--tcn-norm", default="batch", choices=("none", "batch"))
    parser.add_argument("--tcn-kernel", type=int, default=3)
    parser.add_argument("--tcn-spatial-dropout", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--tcn-dropout-end", action="store_true")
    parser.add_argument("--phonology", type=float, default=0.3, metavar="LAMBDA",
                        help="poids des 6 tetes phonologiques ASL-LEX (0 = sans) ; "
                             "entrainement seulement, absentes des fichiers")
    parser.add_argument("--phonology-pretrain", action=argparse.BooleanOptionalAction,
                        default=True, help="les tetes aussi au pre-entrainement")
    parser.add_argument("--phonology-set", default="base", choices=("base", "fine"),
                        help="composantes predites : base (6) ou fine (17, la "
                             "recette a 1000 signes)")
    parser.add_argument("--head-units", type=int, default=128,
                        help="couche dense avant la sortie ; 512 a 1000 signes "
                             "(widen_head, comme le k-fold)")
    parser.add_argument("--head-dropout", type=float, default=0.5)
    parser.add_argument("--lr-schedule", default="constant",
                        choices=("constant", "cosine", "cyclic"),
                        help="taux d Adam de l affinage ; cyclic a 1000 signes, "
                             "un instantane a la fin de chaque cycle")
    parser.add_argument("--lr-cycles", type=int, default=5)
    parser.add_argument("--lr-cycle-start", type=int, default=0, metavar="EPOCH",
                        help="taux constant jusqu a cette epoch, les cycles ensuite")
    parser.add_argument("--lr-floor", type=float, default=0.01,
                        help="taux en fin de cycle, en part du taux de depart")
    parser.add_argument("--pretrain-batch", type=int, default=128,
                        help="lot du pre-entrainement (0 = --batch)")
    parser.add_argument("--pretrain-scaling", default="adam",
                        choices=("none", "lr", "adam"),
                        help="Adam adapte au lot du pre-entrainement (Malladi)")
    parser.add_argument("--fast-prep", action=argparse.BooleanOptionalAction,
                        default=True, help="preparation en 16 morceaux sur plusieurs fils")
    parser.add_argument("--prep-threads", type=int, default=8)
    parser.add_argument("--bn-recalibration", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="a chaque instantane, BatchNorm remesuree sans dropout "
                             "sur les clips de l epoch avant la sauvegarde, puis "
                             "remise pour la suite de l entrainement. +0.11 point "
                             "sur 5 folds (4 sur 5, l autre a -0.01), quelques "
                             "secondes, rien a l inference")
    parser.add_argument("--no-load-cache", action="store_true",
                        help="relire les fichiers de features au lieu du cache")
    parser.add_argument("--layer-norm", action="store_true",
                        help="LayerNormalization avant le GRU (voir "
                             "build_model) ; pas dans la baseline")
    parser.add_argument("--pretrain-variants", default="all",
                        choices=("", "all", "dominant", "split"),
                        help="filtrage des variantes de l echafaudage seul. "
                             "'all' lui rend 396 clips que 'dominant' ecarte, "
                             "au prix d etiquettes contradictoires dont "
                             "l echafaudage n a pas besoin.")
    args = parser.parse_args()
    if custom_head(args) and args.pretrain_vocab:
        parser.error("--head-units / --head-dropout : pas avec --pretrain-vocab "
                     "(le transfert des poids suppose la tete de build_model)")
    if args.lr_schedule == "cyclic" and (
            args.lr_cycles < 1 or not 0 <= args.lr_cycle_start < args.epochs
            or (args.epochs - args.lr_cycle_start) // args.lr_cycles < 2):
        parser.error("--lr-schedule cyclic : il faut au moins 2 epochs par cycle "
                     "apres --lr-cycle-start")
    if args.lr_schedule == "cyclic" and args.snapshots > args.lr_cycles:
        parser.error("--snapshots : au plus un instantane par cycle (--lr-cycles)")
    device = compute_device(args.deterministic)
    print(f"calcul sur {device}"
          f"{', deterministe (sans XLA)' if args.deterministic else ', XLA'}")

    gating = bool(args.gate or args.gate_inside or args.gate_conflict)
    # Sans BatchNorm il n y a rien a remesurer : l option ne fait rien, et la
    # fiche ne doit pas dire le contraire.
    recalibrated = bool(args.bn_recalibration and args.cell == "tcn"
                        and args.tcn_norm == "batch")

    records = cached_sequences(args.variants, args.features_dir,
                               use_cache=not args.no_load_cache,
                               with_confidence=args.confidence,
                               with_meta=gating, with_tips=False)

    # Les 50 cibles viennent du dossier de reference, pas des 300 gloses
    # presentes ici : sinon on entrainerait sur un autre vocabulaire que
    # celui mesure, sans que rien ne le signale.
    # Par rang ASL-LEX si les clips en portent un, sinon par nombre de clips.
    # Sans --vocab-from, les clips deja charges suffisent : relire tout le
    # dossier pour ses seules metadonnees prenait une demi-minute.
    reference = (load_sequences(args.variants, args.vocab_from, metadata_only=True)
                 if args.vocab_from else records)
    target_glosses = top_glosses(reference, args.vocab)

    glosses = sorted(target_glosses)
    index = {g: i for i, g in enumerate(glosses)}

    selected = [r for r in records if r["gloss"] in target_glosses]
    absent = sorted(target_glosses - {r["gloss"] for r in selected})
    if absent:
        raise SystemExit(
            f"{len(absent)} gloses cibles absentes de {args.features_dir} : "
            f"{absent}")

    # Rempli sur place, comme le k-fold : np.stack d une liste de clips deja
    # rembourres en gardait une seconde copie (1 Go a 1000 signes).
    features = np.empty((len(selected), MAX_LEN, selected[0]["features"].shape[1]),
                        dtype=np.float32)
    for position, record in enumerate(selected):
        features[position] = pad_sequence(record["features"])
    labels = np.array([index[r["gloss"]] for r in selected], dtype=np.int32)

    keep_columns = drop_z_indices(features.shape[2]) if args.no_z else None

    # La disposition ne peut pas etre devinee quand il y a une queue : 106
    # colonnes se lisent aussi bien comme 9 points de pose plus 2 confiances
    # que comme 10 points de pose, et le second ferait negater une confiance
    # au miroir. Voir Layout.from_dim.
    tail = 2 if args.confidence else 0
    layout = Layout.from_dim(features.shape[2] - tail)
    layout.tail = tail

    width = 26 if args.handshape_full else 8
    feature_dim = ((len(keep_columns) if keep_columns is not None
                    else features.shape[2])
                   + (23 if args.rich else 0)
                   + (width if (args.handshape or args.handshape_full) else 0))

    def apply_gate(batch, items, label):
        """Le filtrage, a l identique du k-fold.

        En mode brut les deux mains sont toujours ecrites, drapeaux a 1 :
        sans cet appel le modele verrait des mains que la mesure lui avait
        cachees, et la demo filtrerait une entree que l entrainement n avait
        jamais filtree.
        """
        scores = np.stack([pad_sequence(r["meta"]["hand_scores"])
                           for r in items])
        inside = np.stack([pad_sequence(r["meta"]["hand_inside"])
                           for r in items])
        conflict = np.stack([
            pad_sequence(
                r["meta"]["hand_conflict"].astype(np.float32)[:, None])[:, 0]
            for r in items]).astype(bool)

        def kept(array):
            return float((array[..., layout.left_flag] > 0.5).mean()
                         + (array[..., layout.right_flag] > 0.5).mean()) / 2.0

        before = kept(batch)
        out = gate_hands(batch, layout, scores, inside, conflict,
                         threshold=args.gate, soft=args.gate_soft,
                         inside_threshold=args.gate_inside,
                         use_conflict=args.gate_conflict)
        print(f"filtrage {label} : seuil {args.gate}"
              f"{' doux' if args.gate_soft else ' dur'}"
              f"{f', hors-cadre {args.gate_inside}' if args.gate_inside else ''}"
              f"{', conflits' if args.gate_conflict else ''}"
              f"   mains gardees {before:.1%} -> {kept(out):.1%}")
        return out

    if gating:
        features = apply_gate(features, selected, "cible")

    if not args.pretrain_vocab:
        # Les sequences sont dans `features`, filtrees : les garder aussi dans
        # les enregistrements coutait ~1.2 Go a 1000 signes (mesure du
        # k-fold). Avec un echafaudage, cached_sequences peut lui rendre ces
        # MEMES enregistrements : on n y touche pas.
        for record in records:
            record.pop("features", None)
            record.pop("meta", None)
        release_memory()

    own = collections.Counter(r["gloss"] for r in selected)
    print(f"{len(selected)} sequences, {len(glosses)} gloses, "
          f"{feature_dim} dimensions, projection {args.project}")
    print(f"{args.seeds} graines x {args.snapshots} instantanes = "
          f"{args.seeds * args.snapshots} modeles, {args.epochs} epochs")
    print()

    pretrain = None
    if args.pretrain_vocab:
        # Chargement SEPARE : l echafaudage a son propre filtrage de
        # variantes, et il couvre les 300 gloses du dossier, pas les 50
        # cibles. Meme dossier, donc memes colonnes et meme extracteur.
        chosen = args.pretrain_variants or args.variants
        extra = cached_sequences(chosen, args.features_dir,
                                 use_cache=not args.no_load_cache,
                                 with_confidence=args.confidence,
                                 with_meta=gating, with_tips=False)
        wide = top_glosses(extra, args.pretrain_vocab)
        extra = [r for r in extra if r["gloss"] in wide]
        wide_index = {g: i for i, g in enumerate(sorted(wide))}

        pre_x = np.stack([pad_sequence(r["features"]) for r in extra])
        if gating and args.gate_pretrain:
            # Hors drapeau, l echafaudage voit les features BRUTES. C etait
            # tentant de le filtrer comme la cible, et je l avais fait : mais
            # train_kfold ne l a jamais fait, donc le faire ici rendait ce
            # modele different de celui qu on mesure. Visible dans les
            # courbes : e120 0.745 filtre contre 0.527 non filtre.
            pre_x = apply_gate(pre_x, extra, "echafaudage")

        pretrain = (
            pre_x,
            np.array([wide_index[r["gloss"]] for r in extra], dtype=np.int32),
            len(wide),
        )
        print(f"pre-entrainement : {len(extra)} sequences, {len(wide)} gloses, "
              f"variantes {chosen}, {args.pretrain_epochs} epochs")
        print()

    phonology = None
    if args.phonology:
        components = PHONOLOGY_SETS[args.phonology_set]
        table = phonology_table(args.features_dir, components)
        used = {r["gloss"] for r in selected}
        if pretrain is not None:
            used |= {r["gloss"] for r in extra}
        absent = sorted(used - set(table))
        if absent:
            raise SystemExit(f"--phonology : {len(absent)} gloses absentes d ASL-LEX "
                             f"({', '.join(absent[:5])}...)")
        # Un vocabulaire par composante sur la cible ET l echafaudage : les
        # tetes ont la meme taille aux deux phases, et passent de l une a
        # l autre. Meme construction que train_kfold.
        values = [sorted({table[g][k] for g in used} - {None})
                  for k in range(len(components))]

        def encode(items):
            return [np.array([values[k].index(table[r["gloss"]][k])
                              if table[r["gloss"]][k] is not None else -1
                              for r in items], dtype=np.int32)
                    for k in range(len(components))]

        phonology = ([len(v) for v in values], encode(selected),
                     encode(extra) if pretrain is not None else None)
        print("phonologie (poids {}) : {}".format(args.phonology, ", ".join(
            f"{c.split('.')[0]} {n}" for c, n in zip(components, phonology[0]))))
        print()

    # L extracteur se deduisait du nom du dossier ("rtm" dedans) :
    # data/asl_citizen/features n en contient pas, et le modele aurait ete
    # etiquete MediaPipe, que la demo RTMPose refuse. Les clips qui portent un
    # detecteur viennent forcement de RTMPose.
    dataset = dataset_of(args.features_dir)
    extractor = ("rtmpose" if "rtm" in args.features_dir or dataset == "aslc"
                 else "mediapipe")
    name = model_name(dataset, args.cell, args.vocab)

    # La fiche cite une mesure, et seulement une mesure faite sur les memes
    # features ET avec la meme recette. Verifie AVANT d entrainer : une
    # recette qui differe se decouvrait sinon apres une heure de calcul.
    kfold = None
    kfold_path = args.kfold
    if kfold_path is None:
        kfold_path = ASLC_KFOLD_PATH if dataset == "aslc" else KFOLD_PATH
    if kfold_path and os.path.exists(kfold_path):
        with open(kfold_path, encoding="utf-8") as handle:
            kfold = json.load(handle)
        measured_on = kfold.get("features_dir")
        here = os.path.relpath(args.features_dir, PROJECT_ROOT)
        if measured_on is not None and os.path.normpath(measured_on) != os.path.normpath(here):
            raise SystemExit(
                f"{kfold_path} a ete mesure sur {measured_on}, ce modele est "
                f"entraine sur {here} : la fiche citerait la precision d un "
                f"autre modele.")
        mine = {"cell": args.cell, "epochs": args.epochs, "units": args.units,
                "project": args.project, "rich": bool(args.rich),
                "confidence": bool(args.confidence),
                "handshape_full": bool(args.handshape_full),
                "label_smoothing": args.label_smoothing, "vocab": args.vocab,
                "pretrain_vocab": args.pretrain_vocab,
                "pretrain_epochs": args.pretrain_epochs,
                "gate_pretrain": bool(args.gate_pretrain), "gate": args.gate,
                "gate_inside": args.gate_inside,
                "gate_conflict": bool(args.gate_conflict),
                "gate_soft": bool(args.gate_soft), "readout": args.readout,
                "layer_norm": bool(args.layer_norm),
                "tcn_norm": args.tcn_norm, "tcn_kernel": args.tcn_kernel,
                "tcn_spatial_dropout": bool(args.tcn_spatial_dropout),
                "tcn_dropout_end": bool(args.tcn_dropout_end),
                "phonology": args.phonology or None,
                "phonology_pretrain": bool(args.phonology_pretrain),
                "pretrain_batch": args.pretrain_batch or args.batch,
                "pretrain_scaling": args.pretrain_scaling,
                "fast_prep": bool(args.fast_prep),
                "head_units": args.head_units, "head_dropout": args.head_dropout,
                "phonology_set": args.phonology_set if args.phonology else None,
                "batch": args.batch, "lr_schedule": args.lr_schedule,
                "lr_cycles": args.lr_cycles if args.lr_schedule == "cyclic" else None,
                "lr_cycle_start": (args.lr_cycle_start
                                   if args.lr_schedule == "cyclic" else None),
                "lr_floor": args.lr_floor if args.lr_schedule != "constant" else None}
        if not args.pretrain_vocab and not kfold.get("pretrain_vocab"):
            # Sans pre-entrainement, ses reglages ne decrivent rien : le k-fold
            # a 1000 signes les enregistre a leurs valeurs par defaut, qui ne
            # sont pas celles de ce script.
            for key in ("pretrain_epochs", "pretrain_batch", "pretrain_scaling",
                        "phonology_pretrain", "gate_pretrain"):
                mine.pop(key)
        # Seulement ce que le k-fold enregistre : les anciens resultats WLASL
        # ne portent pas ces cles.
        differs = {k: (kfold[k], v) for k, v in mine.items()
                   if k in kfold and kfold[k] != v}
        if differs:
            raise SystemExit(
                f"{kfold_path} mesure une autre recette que celle-ci : "
                + ", ".join(f"{k} {a!r} la-bas, {b!r} ici"
                            for k, (a, b) in differs.items())
                + ". Passer les memes options, ou --kfold vers la bonne mesure.")
        # Un modele recalibre doit citer le plateau recalibre : le k-fold doit
        # l avoir mesure, et sur tous ses folds. Verifie AVANT l entrainement.
        recalibrated_curves = kfold.get("curves_bn_recalibrated")
        if recalibrated and (not recalibrated_curves
                             or any(c is None for c in recalibrated_curves)):
            raise SystemExit(
                f"{kfold_path} n a pas mesure BatchNorm remesuree sur tous ses "
                f"folds : --kfold vers un run --bn-recalibration, ou "
                f"--no-bn-recalibration.")

    saved = []
    for seed_index in range(args.seeds):
        print(f"  graine {seed_index + 1}/{args.seeds}")

        def keep_snapshot(snapshot_index, model, epoch, _seed=seed_index):
            path = model_path(_seed, extractor, snapshot_index, dataset, name)
            model.save(path)
            saved.append((os.path.relpath(path, PROJECT_ROOT), epoch))

        train_one(args.seed + seed_index * 100, features, labels,
                  len(glosses), args, pretrain, keep_columns, layout,
                  on_snapshot=keep_snapshot, phonology=phonology)

    # Avant le garde-fou du dossier, la fiche citait TOUJOURS le k-fold
    # WLASL : un modele ASL Citizen serait parti en annoncant 0.7623, chiffre
    # mesure sur un autre jeu de donnees.
    expected = None
    if kfold is not None:
        # per_fold_plateau, jamais per_fold : le second est la derniere epoch,
        # et confondre les deux a deja produit un resultat de signe faux
        # (section 7.6).
        plateau = np.array(kfold["per_fold_plateau"])
        if recalibrated:
            # Meme fenetre que per_fold_plateau : les 30 dernieres epochs.
            plateau = np.array([np.mean(c[-30:]) for c in kfold["curves_bn_recalibrated"]])
        expected = {
            "mean": round(float(plateau.mean()), 4),
            "std": round(float(plateau.std()), 4),
            "measure": "plateau (moyenne des 30 dernieres epochs, un modele)",
            "folds": kfold["folds"],
            "chance": round(1 / len(glosses), 4),
            "bn_recalibrated": recalibrated,
            "measured_config": os.path.basename(kfold_path),
            "caveat": KFOLD_CAVEAT if kfold_path == KFOLD_PATH else None,
        }
        # Le k-fold a mesure l ensemble d instantanes lui-meme, aux MEMES
        # epochs : c est alors ce modele-ci, et c est ce chiffre qu on cite.
        # Le plateau reste dans la fiche, comme la mesure d un modele seul.
        ensemble = kfold.get("per_fold_snapshot_ensemble")
        shipped = snapshot_epochs(args.epochs, args.snapshots, args.lr_schedule,
                                  args.lr_cycles, args.lr_cycle_start)
        if (ensemble and None not in ensemble and not recalibrated
                and kfold.get("snapshot_epochs") == shipped):
            ensemble = np.array(ensemble, dtype=float)
            expected.update(
                mean=round(float(ensemble.mean()), 4),
                std=round(float(ensemble.std()), 4),
                measure=f"ensemble des {len(shipped)} instantanes (epochs {shipped}), "
                        f"moyenne avec le miroir",
                plateau_mean=round(float(plateau.mean()), 4))
            if args.seeds != kfold.get("seeds", 1):
                expected["caveat"] = (
                    f"mesure a {kfold.get('seeds', 1)} graine(s), livre a "
                    f"{args.seeds} : l ensemble livre est plus grand que celui "
                    f"mesure, donc plutot un peu meilleur")

    metadata = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": {
            "gru": "ensemble de GRU bidirectionnels 2 couches",
            "lstm": "ensemble de LSTM bidirectionnels 2 couches",
            "stack": "ensemble GRU puis LSTM bidirectionnels",
            "tcn": "ensemble de TCN a convolutions dilatees non causales",
            "stgcn": "ensemble de ST-GCN sur les 51 articulations du squelette",
        }[args.cell] + " sur sequences de landmarks",
        "cell": args.cell,
        "readout": args.readout,
        "layer_norm": bool(args.layer_norm),
        "tcn_norm": args.tcn_norm if args.cell == "tcn" else None,
        "tcn_kernel": args.tcn_kernel if args.cell == "tcn" else None,
        "tcn_spatial_dropout": bool(args.tcn_spatial_dropout) if args.cell == "tcn" else None,
        "tcn_dropout_end": bool(args.tcn_dropout_end) if args.cell == "tcn" else None,
        # Entrainement seulement : les fichiers ne rendent que le signe.
        "phonology": args.phonology or None,
        "phonology_pretrain": bool(args.phonology_pretrain) if args.phonology else None,
        "phonology_set": args.phonology_set if args.phonology else None,
        "head_units": args.head_units,
        "head_dropout": args.head_dropout,
        "lr_schedule": args.lr_schedule,
        "lr_cycles": args.lr_cycles if args.lr_schedule == "cyclic" else None,
        "lr_cycle_start": args.lr_cycle_start if args.lr_schedule == "cyclic" else None,
        "lr_floor": args.lr_floor if args.lr_schedule != "constant" else None,
        "vocab": args.vocab,
        "pretrain_batch": args.pretrain_batch or args.batch,
        "pretrain_scaling": args.pretrain_scaling,
        "fast_prep": bool(args.fast_prep),
        # Statistiques des BatchNorm remesurees sans dropout a chaque
        # instantane ; elles sont dans les fichiers, la demo n a rien a faire.
        "bn_recalibration": recalibrated,
        "deterministic": bool(args.deterministic),
        "device": device,
        "models": [path for path, _ in saved],
        "snapshot_epochs": [epoch for _, epoch in saved],
        "classes": glosses,
        "num_classes": len(glosses),
        "sequences": len(selected),
        "clips_per_gloss": {g: own[g] for g in glosses},
        "max_len": MAX_LEN,
        "feature_dim": int(feature_dim),
        "drop_z": bool(args.no_z),
        "rich": bool(args.rich),
        "confidence": bool(args.confidence),
        "handshape": bool(args.handshape or args.handshape_full),
        "handshape_full": bool(args.handshape_full),
        "project": int(args.project),
        # La demo DOIT rejouer ce filtrage : les features d entrainement sont
        # brutes, donc ces quatre valeurs font partie de la definition de
        # l entree du modele, et non d un reglage de l extraction.
        "raw_features": True,
        "extraction_threshold": extraction_threshold(args.features_dir),
        **stored_facts(args.features_dir),
        "gate": float(args.gate),
        "gate_inside": float(args.gate_inside),
        "gate_conflict": bool(args.gate_conflict),
        "gate_soft": bool(args.gate_soft),
        "features_dir": os.path.relpath(args.features_dir, PROJECT_ROOT),
        "vocab_from": (os.path.relpath(args.vocab_from, PROJECT_ROOT)
                       if args.vocab_from else None),
        "extractor": extractor,
        "keep_columns": keep_columns.tolist() if keep_columns is not None else None,
        "seeds": args.seeds,
        "snapshots": args.snapshots,
        "pretrain_epochs": args.pretrain_epochs,
        "units": args.units,
        "epochs": args.epochs,
        "label_smoothing": args.label_smoothing,
        "variants": args.variants,
        "pretrain_vocab": args.pretrain_vocab,
        "pretrain_variants": args.pretrain_variants or args.variants,
        "gate_pretrain": bool(args.gate_pretrain),
        "expected_accuracy": expected,
        "accuracy_note": (
            "expected_accuracy vient de la validation croisee par signeur "
            "(train_kfold.py, configuration identique), pas de ce modele : "
            "celui-ci est entraine sur toutes les donnees et n'a pas "
            "d'ensemble de test propre."
        ),
    }

    with open(meta_path(extractor, dataset, name), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print()
    print(f"  {len(saved)} modeles sauvegardes")
    print(f"  fiche : {meta_path(extractor, dataset, name)}")
    if expected:
        print(f"  precision attendue (k-fold) : {expected['mean']:.4f} "
              f"+- {expected['std']:.4f}  (hasard {expected['chance']})")


if __name__ == "__main__":
    main()
