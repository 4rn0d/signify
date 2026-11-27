"""Comparateur en direct de trois detecteurs, sur la MEME image de la webcam.

  1. RTMPose (Wholebody, le detecteur des modeles actuels). Il voit la
     personne entiere a 256x192 : une main n y fait que ~34x34 pixels.
  2. RTMPose + modele de main : RTMPose trouve le corps, le visage et OU est
     chaque main (ce qu il fait bien, meme mains jointes) ; chaque main est
     ensuite recadree a 256x256 pour le modele de main de rtmlib
     (RTMPose-m, entraine sur des mains seules). La precision de MediaPipe
     avec la robustesse de RTMPose, si le recadrage tient quand les mains
     se touchent : c est ce qu on teste.
  3. MediaPipe Holistic (HolisticLandmarker, celui de WLASL), sur le CPU.

Chaque panneau affiche son temps par frame et la part des frames ou il voit
chaque main, sur les 4 dernieres secondes :
  - RTMPose : une main compte si elle passe le filtre de l entrainement
    (confiance moyenne >= 0.7, la moitie de ses points dans l image). En
    dessous elle est dessinee en GRIS : le modele de signes ne la voit pas.
  - RTMPose + main : une main compte si RTMPose la situe (confiance >= 0.3,
    dans l image) et que le modele de main y croit (confiance moyenne >= le
    seuil, touche t ; 0.25 par defaut, l equivalent du 0.7 de RTMPose, voir
    HAND_GATES). Les deux confiances sont affichees.
  - MediaPipe : une main compte si elle est rendue (pas de confiance par main).

Outil de jugement, pas de classification : aucun modele de signes n est
charge. A essayer : main de profil, doigts qui se croisent, mains qui se
touchent (PAPER, SCHOOL, HELP), main sur la poitrine ou au visage.

Touches : q quitter | 1 2 3 afficher/masquer chaque panneau | t seuil du
modele de main | f visage

    python src/core/webcam_compare_viewer.py
    python src/core/webcam_compare_viewer.py --tensorrt   # detecteur RTMPose
                                                          # sur TensorRT, comme la demo
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_rtmpose import HAND_SCORE_THRESHOLD, INSIDE_THRESHOLD
from gpu_setup import enable_cuda_dlls
from hand_identity import inside_fraction

enable_cuda_dlls()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLISTIC_MODEL = os.path.join(PROJECT_ROOT, "models", "wlasl", "holistic_landmarker.task")
# Le modele de pose de la solution Hand de rtmlib : RTMPose-m, 256x256,
# entraine sur cinq jeux de mains. Telecharge par rtmlib au premier lancement.
HAND_MODEL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
              "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip")

# COCO-WholeBody : 0-16 corps, 23-90 visage, 91-111 main gauche, 112-132 droite.
RTM_FACE = slice(23, 91)
RTM_HANDS = (slice(91, 112), slice(112, 133))
RTM_BODY_LINKS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
# MediaPipe Pose, 33 points : memes segments du haut du corps.
MP_BODY_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
# Les 21 points de main ont la meme numerotation partout (RTMW, modele de
# main, MediaPipe) : poignet, puis pouce, index, majeur, annulaire, auriculaire.
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
              (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]

POINT_SCORE = 0.3        # en dessous, RTMPose ne place pas vraiment le point
LOCATE_SCORE = 0.3       # RTMPose situe une main a recadrer
# Le modele de main a ses propres confiances, plus basses : mediane 0.23,
# 0.30 sur les mains ou RTMPose est >= 0.85 (944 mains de 30 clips ASL
# Citizen, ses points a 4 % de la boite de ceux de RTMPose). 0.25 garde la
# meme part des mains (42 %) que le 0.7 de RTMPose (41 %) : par defaut.
HAND_GATES = (0.15, 0.2, 0.25, 0.3)
DEFAULT_GATE = 2
BOX_MARGIN = 1.15        # en plus des 25 % que rtmlib ajoute lui-meme
MIN_BOX = 40             # pixels : une main plus petite n a rien a recadrer
WINDOW_S = 4.0
MAX_WIDTH = 1800         # trois panneaux de 640 depassent un ecran de portable

C_HANDS = ((60, 160, 255), (255, 200, 60))   # main gauche orange, droite bleu clair (BGR)
C_BODY = (200, 200, 200)
C_FACE = (120, 220, 120)
C_REJECTED = (110, 110, 110)
C_TEXT = (235, 235, 235)
C_DIM = (160, 160, 160)


def mirror(points, width):
    """Inference sur l image NON retournee (sinon gauche et droite
    s echangent), affichage en miroir : on retourne les x apres coup."""
    points = np.asarray(points, dtype=np.float32).copy()
    points[..., 0] = width - points[..., 0]
    return points


def draw_hand(frame, points, colour, thickness=2):
    for a, b in HAND_LINKS:
        cv2.line(frame, tuple(points[a].astype(int)), tuple(points[b].astype(int)),
                 colour, thickness, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, tuple(point.astype(int)), 3, colour, -1, cv2.LINE_AA)


def draw_links(frame, points, links, colour, valid=None):
    for a, b in links:
        if valid is not None and not (valid[a] and valid[b]):
            continue
        cv2.line(frame, tuple(points[a].astype(int)), tuple(points[b].astype(int)),
                 colour, 2, cv2.LINE_AA)


def draw_dots(frame, points, colour, radius=1):
    for point in points:
        cv2.circle(frame, tuple(point.astype(int)), radius, colour, -1)


def panel(frame, lines, x=10, y=10, width=330):
    height = 8 + 20 * len(lines)
    region = frame[y:y + height, x:x + width]
    if region.size:
        cv2.addWeighted(np.full_like(region, 20), 0.6, region, 0.4, 0, region)
    for index, (text, colour) in enumerate(lines):
        cv2.putText(frame, text, (x + 8, y + 18 + 20 * index),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


class Stats:
    """Temps par frame (30 dernieres) et presence des mains (4 dernieres s)."""

    def __init__(self):
        self.times = deque(maxlen=30)
        self.hands = deque()

    def update(self, seconds, seen, now):
        self.times.append(seconds)
        self.hands.append((now, seen[0], seen[1]))
        while self.hands and now - self.hands[0][0] > WINDOW_S:
            self.hands.popleft()

    def lines(self, name):
        if not self.times:
            return [(name, C_TEXT)]
        ms = 1000 * float(np.mean(self.times))
        left = np.mean([h[1] for h in self.hands])
        right = np.mean([h[2] for h in self.hands])
        return [(f"{name}   {ms:.0f} ms/frame", C_TEXT),
                (f"main G {left:4.0%}   main D {right:4.0%}   ({WINDOW_S:.0f} s)", C_DIM)]


def rtm_person(model, frame):
    """Points et confiances de la premiere personne, ou (None, None)."""
    keypoints, scores = model(frame)
    if len(keypoints) == 0:
        return None, None
    return np.asarray(keypoints)[0], np.asarray(scores)[0]


def draw_body(view, points, score, show_face):
    draw_links(view, points, RTM_BODY_LINKS, C_BODY, score >= POINT_SCORE)
    if show_face:
        draw_dots(view, points[RTM_FACE][score[RTM_FACE] >= POINT_SCORE], C_FACE, 2)


def view_rtmpose(frame, raw, score, show_face):
    """Panneau 1 : RTMPose tel que le modele de signes le recoit."""
    height, width = frame.shape[:2]
    view = cv2.flip(frame, 1)
    if raw is None:
        return view, (False, False)
    points = mirror(raw, width)
    draw_body(view, points, score, show_face)
    seen = []
    for part, colour in zip(RTM_HANDS, C_HANDS):
        confidence = float(score[part].mean())
        # Meme regle que l extraction (extract_rtmpose.frame_features).
        kept = (confidence >= HAND_SCORE_THRESHOLD
                and inside_fraction(raw[part], width, height) >= INSIDE_THRESHOLD)
        if kept:
            draw_hand(view, points[part], colour)
        elif confidence >= POINT_SCORE:
            draw_hand(view, points[part], C_REJECTED, 1)
        seen.append(kept)
    return view, tuple(seen)


def hand_boxes(raw, score, width, height):
    """Une boite carree par main que RTMPose situe, ou None."""
    boxes = []
    for part in RTM_HANDS:
        if (float(score[part].mean()) < LOCATE_SCORE
                or inside_fraction(raw[part], width, height) < INSIDE_THRESHOLD):
            boxes.append(None)
            continue
        points = raw[part]
        good = score[part] >= POINT_SCORE
        if good.sum() >= 5:
            points = points[good]
        (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
        side = max(x1 - x0, y1 - y0, MIN_BOX) * BOX_MARGIN
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        boxes.append([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2])
    return boxes


def view_refined(hand_model, frame, raw, score, gate, show_face):
    """Panneau 2 : corps et visage de RTMPose, mains du modele de main."""
    height, width = frame.shape[:2]
    view = cv2.flip(frame, 1)
    if raw is None:
        return view, (False, False), [None, None]
    draw_body(view, mirror(raw, width), score, show_face)
    seen, confidences = [], []
    for box, part, colour in zip(hand_boxes(raw, score, width, height), RTM_HANDS, C_HANDS):
        if box is None:
            seen.append(False)
            confidences.append(None)
            continue
        points, scores = hand_model(frame, bboxes=[box])
        confidence = float(scores[0].mean())
        kept = confidence >= gate
        draw_hand(view, mirror(points[0], width), colour if kept else C_REJECTED,
                  2 if kept else 1)
        seen.append(kept)
        confidences.append((float(score[part].mean()), confidence))
    return view, tuple(seen), confidences


def view_mediapipe(landmarker, frame, stamp_ms, show_face):
    """Panneau 3 : MediaPipe Holistic."""
    import mediapipe as mp

    height, width = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = landmarker.detect_for_video(image, stamp_ms)
    view = cv2.flip(frame, 1)

    def pixels(landmarks):
        return mirror(np.array([[p.x * width, p.y * height] for p in landmarks]), width)

    if result.pose_landmarks:
        draw_links(view, pixels(result.pose_landmarks), MP_BODY_LINKS, C_BODY)
    if show_face and result.face_landmarks:
        draw_dots(view, pixels(result.face_landmarks), C_FACE, 1)
    seen = []
    for landmarks, colour in zip((result.left_hand_landmarks, result.right_hand_landmarks),
                                 C_HANDS):
        if landmarks:
            draw_hand(view, pixels(landmarks), colour)
        seen.append(bool(landmarks))
    return view, tuple(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mode", default="balanced",
                        choices=("performance", "lightweight", "balanced"),
                        help="modele RTMPose (balanced : celui des features)")
    parser.add_argument("--tensorrt", action="store_true",
                        help="detecteur RTMPose sur TensorRT, comme la demo")
    args = parser.parse_args()

    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from rtmlib import RTMPose, Wholebody

    rtm = Wholebody(mode=args.mode, backend="onnxruntime", device="cuda")
    if args.tensorrt:
        from webcam_demo_rtm import use_tensorrt
        use_tensorrt(rtm)
    print(f"RTMPose {args.mode} | {rtm.pose_model.session.get_providers()[0]}")
    hand_model = RTMPose(HAND_MODEL, model_input_size=(256, 256),
                         backend="onnxruntime", device="cuda")
    print("modele de main RTMPose-m 256x256 | "
          f"{hand_model.session.get_providers()[0]}")
    landmarker = vision.HolisticLandmarker.create_from_options(
        vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HOLISTIC_MODEL),
            running_mode=vision.RunningMode.VIDEO))
    print("MediaPipe Holistic | CPU")
    print("q quitter | 1 2 3 panneaux | t seuil du modele de main | f visage")

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print("Impossible d ouvrir la webcam.")
        return

    names = {"rtm": "RTMPose", "refined": "RTMPose + main", "mp": "MediaPipe Holistic"}
    stats = {name: Stats() for name in names}
    shown = {"rtm": True, "refined": True, "mp": True}
    gate_index = DEFAULT_GATE
    show_face = True
    started = time.monotonic()
    last_stamp = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = time.monotonic()
            panes = []

            raw = score = None
            rtm_seconds = 0.0
            if shown["rtm"] or shown["refined"]:
                # Une seule passe RTMPose pour les deux premiers panneaux.
                begin = time.perf_counter()
                raw, score = rtm_person(rtm, frame)
                rtm_seconds = time.perf_counter() - begin

            if shown["rtm"]:
                view, seen = view_rtmpose(frame, raw, score, show_face)
                stats["rtm"].update(rtm_seconds, seen, now)
                panel(view, stats["rtm"].lines(names["rtm"]))
                panes.append(view)

            if shown["refined"]:
                gate = HAND_GATES[gate_index]
                begin = time.perf_counter()
                view, seen, confidences = view_refined(hand_model, frame, raw, score,
                                                       gate, show_face)
                stats["refined"].update(rtm_seconds + time.perf_counter() - begin,
                                        seen, now)
                # Confiance RTMPose -> confiance du modele de main, par main.
                detail = "   ".join(
                    f"{side} {c[0]:.2f}->{c[1]:.2f}" if c else f"{side} -"
                    for side, c in zip("GD", confidences))
                panel(view, stats["refined"].lines(names["refined"])
                      + [(f"{detail}   seuil {gate}", C_DIM)])
                panes.append(view)

            if shown["mp"]:
                # Le mode VIDEO exige des instants strictement croissants.
                stamp = max(int((now - started) * 1000), last_stamp + 1)
                last_stamp = stamp
                begin = time.perf_counter()
                view, seen = view_mediapipe(landmarker, frame, stamp, show_face)
                stats["mp"].update(time.perf_counter() - begin, seen, now)
                panel(view, stats["mp"].lines(names["mp"]))
                panes.append(view)

            image = np.hstack(panes)
            if image.shape[1] > MAX_WIDTH:
                factor = MAX_WIDTH / image.shape[1]
                image = cv2.resize(image, None, fx=factor, fy=factor,
                                   interpolation=cv2.INTER_AREA)
            cv2.imshow("RTMPose | RTMPose + main | MediaPipe Holistic", image)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                show_face = not show_face
            if key == ord("t"):
                gate_index = (gate_index + 1) % len(HAND_GATES)
                stats["refined"] = Stats()
            toggles = {ord("1"): "rtm", ord("2"): "refined", ord("3"): "mp"}
            if key in toggles:
                name = toggles[key]
                # Au moins un panneau reste affiche.
                if not shown[name] or sum(shown.values()) > 1:
                    shown[name] = not shown[name]
                    # Les mesures d un panneau masque repartent a zero.
                    stats[name] = Stats()
    finally:
        capture.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
