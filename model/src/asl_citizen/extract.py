"""Extraction d ASL Citizen, avec le pipeline EXACT de la demo.

Trois choix, chacun tire d une erreur deja payee sur WLASL.

1. Le detecteur est celui de la demo, TensorRT compris (`use_tensorrt`,
   importe tel quel). Sur WLASL, l entrainement tournait sur CUDA et la demo
   sur TensorRT : 4.4% des frames divergeaient, et TF32 interdisait de les
   reconcilier. Ici les deux cotes executent le meme moteur, donc la derive
   disparait par construction.

2. Mode BRUT : les deux mains toujours ecrites, avec leurs confiances, leur
   part hors cadre et le drapeau de conflit. Le filtrage se fait a
   l entrainement, par gate_hands, reglable sans reextraire.

3. TOUTES les frames, avec leur horodatage reel, et rien d autre. Sur WLASL
   l extraction plafonnait a 150 frames et pad_sequence gardait les 80 du
   milieu : a 15 fps ces 80 frames couvrent 5.3 s, et le milieu du clip n est
   pas forcement le milieu du signe. Le reechantillonnage a 30 fps et le
   placement de la fenetre se font au chargement, pour pouvoir les regler
   sans reextraire. L horodatage vient du decodeur (CAP_PROP_POS_MSEC) : des
   videos enregistrees dans un navigateur ont souvent une cadence variable,
   que index / fps ne saurait pas decrire.

    python src/asl_citizen/extract.py --ranks 1-100      # la cible
    python src/asl_citizen/extract.py --ranks 101-400    # l echafaudage

Reprend la ou il s est arrete : un clip deja ecrit est saute.
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src", "core"))

from gpu_setup import enable_cuda_dlls  # noqa: E402

enable_cuda_dlls()

import extract_rtmpose  # noqa: E402
from extract_rtmpose import (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER,  # noqa: E402
                             FEATURE_DIM, HAND_POINTS, POSE_SCORE_THRESHOLD,
                             frame_features, hand_confidences, hand_point_confidences)
from webcam_demo_rtm import use_tensorrt  # noqa: E402

CITIZEN = os.path.join(PROJECT_ROOT, "data", "asl_citizen", "ASL_Citizen")
RANKED = os.path.join(PROJECT_ROOT, "data", "asl_citizen", "ranked_signs.json")
FEATURES_DIR = os.path.join(PROJECT_ROOT, "data", "asl_citizen", "features")
REPORT = os.path.join(PROJECT_ROOT, "data", "asl_citizen", "extract_report.json")

MIN_DETECT_RATIO = 0.3

# COCO-WholeBody : les 68 points du visage. RTMW les calcule a chaque frame ;
# l extraction d origine les jetait.
FACE = slice(23, 91)
FACE_POINTS = 68


def parse_ranks(text):
    low, high = (int(x) for x in text.split("-"))
    return low, high


def load_clips(low, high):
    with open(RANKED, encoding="utf-8") as handle:
        ranked = json.load(handle)
    rank = {s["gloss"]: i + 1 for i, s in enumerate(ranked)}
    clips = []
    for split in ("train", "val", "test"):
        with open(os.path.join(CITIZEN, "splits", f"{split}.csv"),
                  encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                r = rank.get(row["Gloss"])
                if r is None or not low <= r <= high:
                    continue
                clips.append({
                    "file": row["Video file"],
                    "gloss": row["Gloss"],
                    "code": row["ASL-LEX Code"],
                    # P12 -> 12 : le harnais attend un entier, comme WLASL.
                    "signer_id": int(row["Participant ID"].lstrip("Pp")),
                    "split": split,
                    "rank": r,
                })
    # Les signes les mieux classes d abord : si l extraction est
    # interrompue, ce qui est fait est ce qui sert en premier.
    clips.sort(key=lambda c: (c["rank"], c["file"]))
    return clips


def face_features(points, confidence):
    """Les 68 points du visage dans le repere des features : origine au milieu
    des epaules, echelle = largeur d epaules, comme frame_features. Zeros si
    les epaules ne sont pas vues, comme le reste de la frame."""
    empty = (np.zeros((FACE_POINTS, 2), np.float32), np.zeros(FACE_POINTS, np.float32))
    if min(confidence[COCO_LEFT_SHOULDER], confidence[COCO_RIGHT_SHOULDER]) < POSE_SCORE_THRESHOLD:
        return empty
    left = np.asarray(points[COCO_LEFT_SHOULDER], dtype=np.float64)
    right = np.asarray(points[COCO_RIGHT_SHOULDER], dtype=np.float64)
    scale = float(np.linalg.norm(left - right))
    if scale < 1e-6:
        return empty
    origin = (left + right) / 2.0
    return (((np.asarray(points[FACE], dtype=np.float64) - origin) / scale).astype(np.float32),
            np.asarray(confidence[FACE], dtype=np.float32))


def frame_record(points, confidence, width, height):
    """Exactement ce que Source.process de la demo calcule, avant filtrage,
    plus le visage. points None : personne trouvee sur cette frame."""
    if points is None:
        return (np.zeros(FEATURE_DIM, dtype=np.float32), (0.0, 0.0),
                np.zeros(HAND_POINTS * 2, dtype=np.float32), (0.0, 0.0),
                False, False, None)
    vector, found = frame_features(points, confidence, width, height)
    return (vector, hand_confidences(confidence),
            hand_point_confidences(confidence),
            getattr(frame_features, "last_inside", (0.0, 0.0)),
            getattr(frame_features, "last_conflict", False), found,
            face_features(points, confidence))


def pose_batch(pose_model, frames, boxes):
    """Le modele de pose sur plusieurs frames en UN appel : son entree a une
    dimension de lot libre ('batch'), et rtmlib ne l exploite pas. Memes
    pretraitement et post-traitement que rtmlib image par image. Mesure sur
    12 clips contre le lot de 1 : 99 % des points identiques, les ecarts sur
    des points de faible confiance (le maximum hesite entre deux pics), une
    decision de main gardee/ecartee changee sur 1758."""
    prepared = [pose_model.preprocess(f, b) for f, b in zip(frames, boxes)]
    batch = np.stack([np.ascontiguousarray(p[0].transpose(2, 0, 1), dtype=np.float32)
                      for p in prepared])
    session = pose_model.session
    outputs = session.run([o.name for o in session.get_outputs()],
                          {session.get_inputs()[0].name: batch})
    results = []
    for i, (_, center, scale) in enumerate(prepared):
        keypoints, scores = pose_model.postprocess([o[i:i + 1] for o in outputs],
                                                   center, scale)
        results.append((np.asarray(keypoints)[0], np.asarray(scores)[0]))
    return results


def process(model, clip, detector, out_dir=FEATURES_DIR, every=1, batch_size=1,
            face=False):
    """Un clip. every : la PERSONNE est cherchee toutes les `every` frames et sa
    boite reutilisee entre deux (les points, eux, sont estimes a chaque
    frame). batch_size : frames par appel du modele de pose. Avec 1 et 1,
    exactement l extraction d origine.

    Mesure sur 20 clips, chercher la personne 1 frame sur 5 : memes mains
    gardees (31.4 %), gigue des mains egale ou un peu plus basse (0.0282
    contre 0.0285 largeur d epaules). La demo doit alors chercher la personne
    au meme rythme.
    """
    stem = os.path.splitext(clip["file"])[0]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{stem}.npz")
    if os.path.exists(out):
        return "cached", None

    capture = cv2.VideoCapture(os.path.join(CITIZEN, "videos", clip["file"]))
    if not capture.isOpened():
        return "unreadable", None
    fps = capture.get(cv2.CAP_PROP_FPS)

    rows, stamps, pending = [], [], []
    box, last_detect = None, 0

    def flush():
        if not pending:
            return
        results = pose_batch(model.pose_model, [p[1] for p in pending],
                             [p[2] for p in pending])
        # Dans l ordre des frames : frame_features garde l etat de la
        # derniere frame (last_inside, last_conflict).
        for (position, frame, _), (points, confidence) in zip(pending, results):
            rows[position] = frame_record(points, confidence, frame.shape[1], frame.shape[0])
        pending.clear()

    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            # Horodatage du decodeur, pas index / fps : voir le docstring.
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if stamp <= 0.0 and index > 0 and fps > 0:
                stamp = index / fps
            stamps.append(stamp)
            if box is None or index - last_detect >= every:
                found = model.det_model(frame)
                box = found[0] if len(found) else None
                last_detect = index
            if box is None:
                rows.append(frame_record(None, None, frame.shape[1], frame.shape[0]))
            else:
                rows.append(None)
                pending.append((len(rows) - 1, frame, box))
                if len(pending) >= batch_size:
                    flush()
            index += 1
        flush()
    except Exception as error:
        return "error", f"{type(error).__name__}: {str(error)[:90]}"
    finally:
        capture.release()

    if not rows:
        return "no_frames", None
    ratio = sum(bool(r[5]) for r in rows) / len(rows)
    if ratio < MIN_DETECT_RATIO:
        return "no_person", round(ratio, 2)

    extra = {}
    if face:
        empty = (np.zeros((FACE_POINTS, 2), np.float32), np.zeros(FACE_POINTS, np.float32))
        faces = [r[6] if r[6] is not None else empty for r in rows]
        extra = {"face": np.stack([f[0] for f in faces]),
                 "face_scores": np.stack([f[1] for f in faces])}

    # Ecriture ATOMIQUE : un processus interrompu en pleine ecriture laissait
    # un .npz tronque, que la reprise prenait pour un clip fini (elle saute
    # tout fichier existant) et que le chargement faisait ensuite echouer.
    # On ecrit a cote, sans l extension .npz que glob ramasserait, puis on
    # renomme : le fichier final existe entier ou n existe pas.
    partial = out + ".tmp"
    with open(partial, "wb") as handle:
        np.savez_compressed(
            handle,
            features=np.array([r[0] for r in rows], dtype=np.float32),
            stamps=np.array(stamps, dtype=np.float64),
            hand_scores=np.array([r[1] for r in rows], dtype=np.float32),
            hand_point_scores=np.array([r[2] for r in rows], dtype=np.float32),
            hand_inside=np.array([r[3] for r in rows], dtype=np.float32),
            hand_conflict=np.array([r[4] for r in rows], dtype=bool),
            hand_threshold=extract_rtmpose.HAND_SCORE_THRESHOLD,
            raw_mode=True,
            detector=detector,
            detect_every=every,
            pose_batch=batch_size,
            gloss=clip["gloss"],
            asl_lex_code=clip["code"],
            signer_id=clip["signer_id"],
            video_id=stem,
            split=clip["split"],
            rank=clip["rank"],
            fps=fps,
            detect_ratio=ratio,
            **extra,
        )
    os.replace(partial, out)
    return "ok", len(rows)


def build_model(tensorrt=True):
    """Le modele de la demo, ou un arret net : jamais un repli silencieux.

    Deux replis ont deja coute cher. Le 30 octobre, `pip install pymupdf` a
    tire le paquet onnxruntime CPU, qui a ecrase onnxruntime-gpu sans un
    message : tout tournait 20x plus lentement. Et si TensorRT echoue,
    use_tensorrt retombe sur CUDA, ce qui va pour une demo mais pas pour une
    extraction : la demo, elle, tournerait sur TensorRT, et les deux cotes
    divergeraient sur 4.4% des frames sans que rien ne le signale.
    """
    from rtmlib import Wholebody

    extract_rtmpose.RAW_MODE = True
    model = Wholebody(mode="balanced", backend="onnxruntime", device="cuda")

    pose = model.pose_model.session.get_providers()[0]
    if pose != "CUDAExecutionProvider":
        raise SystemExit(
            f"Le modele de pose tourne sur {pose}, pas sur CUDA. Le paquet "
            f"onnxruntime CPU a probablement ecrase onnxruntime-gpu. Reparer : "
            f"pip uninstall -y onnxruntime, puis "
            f"pip install --force-reinstall --no-deps onnxruntime-gpu==1.22.0")

    if not tensorrt:
        return model, "cuda"
    if not use_tensorrt(model):
        raise SystemExit(
            "TensorRT n a pas pris le detecteur. Extraire sur CUDA pendant que "
            "la demo tourne sur TensorRT ferait diverger 4.4% des frames. "
            "Reparer TensorRT, ou passer --no-trt ET lancer la demo sans --trt.")
    return model, "tensorrt"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranks", default="1-100",
                        help="rangs de frequence ASL-LEX a extraire, ex. 1-100")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reverse", action="store_true",
                        help="traiter les clips en partant de la fin. Un second "
                             "processus en sens inverse double le debit sans "
                             "interrompre le premier : chacun saute ce que "
                             "l autre a deja ecrit, et ils se rejoignent.")
    parser.add_argument("--shard", default="0/1",
                        help="i/n : ne traiter qu un clip sur n, a partir du "
                             "i-eme. Plusieurs processus en parallele, chacun "
                             "son i, occupent le GPU que l extraction seule "
                             "laisse a moitie inactif entre deux frames. Le "
                             "calcul par frame ne change pas : les features "
                             "sont identiques.")
    parser.add_argument("--no-trt", action="store_true",
                        help="detecteur sur CUDA ; la demo devra alors tourner "
                             "SANS --trt pour rester identique")
    parser.add_argument("--out", default=FEATURES_DIR,
                        help="dossier de sortie. Un autre reglage (--detect-every, "
                             "--pose-batch, --face) va dans un AUTRE dossier : deux "
                             "pipelines melanges dans un dossier ne se distinguent "
                             "plus qu en ouvrant chaque fichier.")
    parser.add_argument("--detect-every", type=int, default=1, metavar="N",
                        help="chercher la personne toutes les N frames et garder sa "
                             "boite entre deux ; les points restent estimes a "
                             "chaque frame. 5 : ~1.75x plus rapide, memes mains "
                             "gardees, gigue egale (voir process)")
    parser.add_argument("--pose-batch", type=int, default=1, metavar="B",
                        help="frames par appel du modele de pose (pose_batch). 16 "
                             "avec 3 processus : 154 frames/s contre 44")
    parser.add_argument("--face", action="store_true",
                        help="garder aussi les 68 points du visage (face, "
                             "face_scores), a cote des 104 colonnes habituelles")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    clips = load_clips(*parse_ranks(args.ranks))
    shard, shards = (int(x) for x in args.shard.split("/"))
    # Un sur n dans l ordre des rangs : chaque processus avance lui aussi des
    # signes les mieux classes vers les moins bien classes.
    clips = clips[shard::shards]
    if args.reverse:
        clips = clips[::-1]
    if args.limit:
        clips = clips[:args.limit]
    # Un rapport par processus : plusieurs processus reecrivant le meme
    # fichier s effaceraient l un l autre.
    base_report = (REPORT if out_dir == os.path.abspath(FEATURES_DIR)
                   else os.path.join(os.path.dirname(out_dir),
                                     f"extract_report_{os.path.basename(out_dir)}.json"))
    report_path = (base_report if shards == 1
                   else base_report.replace(".json", f"_shard{shard}of{shards}.json"))
    if args.reverse:
        report_path = report_path.replace(".json", "_reverse.json")

    model, detector = build_model(tensorrt=not args.no_trt)
    print(f"{len(clips)} clips, rangs {args.ranks}, detecteur {detector}, personne "
          f"toutes les {args.detect_every} frames, lots de {args.pose_batch}"
          f"{', visage' if args.face else ''} -> {out_dir}", flush=True)

    report = {}
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)

    started = time.time()
    done = 0
    for position, clip in enumerate(clips, 1):
        status, detail = process(model, clip, detector, out_dir, args.detect_every,
                                 args.pose_batch, args.face)
        report[clip["file"]] = {"status": status, "detail": detail}
        if status == "ok":
            done += 1
        if position % 100 == 0 or position == len(clips):
            elapsed = time.time() - started
            rate = elapsed / max(done, 1)
            left = rate * sum(1 for c in clips[position:])
            print(f"  {position}/{len(clips)}  {done} extraits  "
                  f"{rate:.2f} s/clip  reste ~{left / 60:.0f} min", flush=True)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(report, handle)

    counts = {}
    for clip in clips:
        s = report[clip["file"]]["status"]
        counts[s] = counts.get(s, 0) + 1
    print(f"  bilan : {counts}")


if __name__ == "__main__":
    main()
