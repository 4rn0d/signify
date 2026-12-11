"""Serveur local de reconnaissance des signes, pour l app.

Deux reconnaissances, chacune executant TEL QUEL le pipeline de sa demo
Python : meme code, donc meme precision, et aucun pretraitement duplique
dans l app (avec le risque que le modele recoive autre chose que ce qu il a
appris).

  POST /letter   une IMAGE (JPEG ou PNG) -> la lettre.
                 Pipeline de model/src/alphabet/webcam_demo_alphabet.py :
                 miroir, main trouvee par MediaPipe et detouree sur fond blanc,
                 modele fusion image + points de la main (0.9277).
  POST /word     une VIDEO de ~4 s (MP4, WebM...) -> les 5 mots les plus
                 probables. Pipeline de model/src/core/webcam_demo_rtm.py :
                 RTMPose image par image, filtrage des mains, grille a 30 fps,
                 80 images centrees sur le mouvement, ensemble de modeles
                 (0.861 sur 100 signes, signeurs jamais vus).
  GET /health    ce qui est charge.

    python backend/server.py                     # http://127.0.0.1:8000
    python backend/server.py --no-words          # lettres seulement

Le modele des mots a besoin du GPU (onnxruntime-gpu, TensorRT) : s il ne se
charge pas, le serveur sert quand meme les lettres et /word repond 503.

Bibliotheque standard seulement (http.server) : rien a installer en plus des
dependances de model/. Un `pip install` de plus avait deja remplace
onnxruntime-gpu par sa version CPU sans prevenir (model/docs/ASL_CITIZEN.md).
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(HERE), "model")
sys.path.insert(0, os.path.join(MODEL, "src", "alphabet"))

import webcam_demo_alphabet as letter_demo  # noqa: E402
from firebase_auth import AuthError, FirebaseTokenVerifier  # noqa: E402
from hand_segmenter import GRABCUT_REALTIME, HandSegmenter  # noqa: E402

# Une video de 4 s fait quelques Mo ; au-dela, c est une erreur ou un abus.
MAX_BODY_BYTES = 64 * 1024 * 1024
TOP_LETTERS = 3
TOP_WORDS = 5
# Comme l extraction d ASL Citizen : une video ou la personne manque dans
# plus de 70% des images ne donne pas une sequence exploitable.
MIN_PERSON_RATIO = 0.3
MIN_FRAMES = 8
# Le detecteur de personne pese ~40 des ~62 ms d une frame. Une personne
# assise devant sa camera ne bouge guere en 4 s : on ne le relance qu une
# frame traitee sur DETECT_EVERY et on reutilise sa boite entre deux. 1 =
# detecteur sur chaque frame, exactement comme l extraction d entrainement.
DETECT_EVERY = max(1, int(os.environ.get("SIGNIFY_DETECT_EVERY", "3")))


class SparseDetector:
    """Le detecteur de rtmlib, relance une frame sur `every`.

    Entre deux detections, la derniere boite est rendue telle quelle : le
    modele de pose recadre donc sur la personne comme avant, a quelques
    pixels pres. Sans personne en cache, on redetecte a chaque frame.
    """

    def __init__(self, detector, every):
        self.detector = detector
        self.session = detector.session      # lu pour la description
        self.every = every
        self.reset()

    def reset(self):
        self.bboxes, self.since = None, 0

    def __call__(self, image):
        if self.bboxes is None or len(self.bboxes) == 0 or self.since >= self.every:
            self.bboxes, self.since = self.detector(image), 0
        self.since += 1
        return self.bboxes


class LetterRecognizer:
    """Le pipeline de la demo des lettres, une image a la fois.

    MediaPipe tourne en mode VIDEO (suivi d une image a l autre, horodatage
    interne) : les images doivent passer une par une, dans l ordre. D ou le
    verrou, le serveur pouvant recevoir deux requetes en meme temps.
    """

    def __init__(self):
        self.predict, self.classes, self.description = letter_demo.load_classifier()
        self.segmenter = HandSegmenter(num_hands=1, **GRABCUT_REALTIME)
        self.lock = threading.Lock()

    def recognize(self, frame_bgr, mirror=True):
        if mirror:
            # Comme la demo, qui retourne la webcam pour un effet miroir. Le
            # modele a appris avec des miroirs, donc les deux mains passent.
            frame_bgr = cv2.flip(frame_bgr, 1)
        with self.lock:
            cleaned, bbox, found = self.segmenter.process(frame_bgr)
            landmarks = self.segmenter.last_landmarks
            if not found or bbox is None:
                return {"hand": False}
            crop = self.segmenter.crop_for_model(cleaned, bbox,
                                                 output_size=letter_demo.IMG_SIZE)
            if crop is None:
                return {"hand": False}
            probabilities = np.asarray(self.predict(crop, landmarks)).reshape(-1)
        order = np.argsort(probabilities)[::-1][:TOP_LETTERS]
        return {
            "hand": True,
            "letter": self.classes[order[0]],
            "confidence": round(float(probabilities[order[0]]), 4),
            "top": [[self.classes[i], round(float(probabilities[i]), 4)] for i in order],
        }

    def close(self):
        self.segmenter.close()


class WordRecognizer:
    """Le pipeline de la demo des mots, sur une video entiere.

    La demo horodate chaque image a la capture ; ici l horodatage vient du
    decodeur (CAP_PROP_POS_MSEC), comme a l extraction d ASL Citizen : une
    video enregistree par une app a souvent une cadence variable, que
    numero / fps ne decrirait pas. Les images ne sont PAS retournees : la demo
    calcule ses features sur l image brute et ne la retourne que pour
    l affichage.
    """

    def __init__(self):
        # Le depot est public : les poids du modele des mots, entraines sur
        # ASL Citizen, n y sont pas et se partagent en prive. On le dit
        # clairement AVANT de charger RTMPose et le GPU, dont l echec donnerait
        # un message bien moins parlant sur une machine sans ces poids.
        card = os.path.join(MODEL, "models", "aslc_gru_rtmpose.meta.json")
        with open(card, encoding="utf-8") as handle:
            weights = [os.path.join(MODEL, p) for p in json.load(handle)["models"]]
        missing = [os.path.basename(p) for p in weights if not os.path.exists(p)]
        if missing:
            raise RuntimeError(
                f"poids du modele des mots absents ({', '.join(missing)}) : "
                f"dezipper aslc_word_model.zip dans model/models/ (archive "
                f"partagee en prive, voir backend/README.md)")

        sys.path.insert(0, os.path.join(MODEL, "src", "core"))
        import webcam_demo_rtm as word_demo

        self.demo = word_demo
        self.predict, self.meta, layout, confidence = word_demo.load_model()
        self.classes = self.meta["classes"]
        self.centred = bool(self.meta.get("timebase"))
        # Un modele appris sur des features TensorRT doit voir des features
        # TensorRT : sur CUDA, 4.4% des images different.
        tensorrt = self.meta.get("detector", "cuda") == "tensorrt"
        self.source = word_demo.Source(
            with_confidence=confidence, layout=layout, tensorrt=tensorrt,
            gate={key: self.meta.get(key) for key in
                  ("raw_features", "gate", "gate_inside", "gate_conflict",
                   "gate_soft", "extraction_threshold")})
        detector = self.source.model.det_model.session.get_providers()[0]
        self.detector = SparseDetector(self.source.model.det_model, DETECT_EVERY)
        self.source.model.det_model = self.detector
        expected = (self.meta.get("expected_accuracy") or {}).get("mean")
        self.description = (f"{self.meta['num_classes']} signes, precision attendue "
                            f"{expected}, pose {self.source.provider}, detecteur {detector} "
                            f"(1 frame sur {DETECT_EVERY})")
        self.lock = threading.Lock()

    def _stamps(self, video_path):
        """Les horodatages de toutes les frames, sans les convertir en images."""
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            return None
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            stamps = []
            while capture.grab():
                stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if stamp <= 0.0 and stamps and fps > 0:
                    stamp = len(stamps) / fps
                stamps.append(stamp)
            return stamps
        finally:
            capture.release()

    def recognize(self, video_path):
        started = time.perf_counter()
        stamps = self._stamps(video_path)
        if stamps is None:
            return None
        # resample() ne garde qu une frame par point de la grille a 30 fps, et
        # ce choix ne depend que des horodatages : on le fait AVANT la pose,
        # pour ne traiter que ces frames-la. Meme sequence qu avant, mais une
        # video a 60 fps coute moitie moins.
        picks = self.demo.timebase.resample_indices(stamps).tolist()
        needed = set(picks)
        last = max(needed) if needed else -1

        vectors, people = {}, 0
        capture = cv2.VideoCapture(video_path)
        try:
            with self.lock:
                self.detector.reset()
                for index in range(last + 1):
                    if index not in needed:
                        if not capture.grab():
                            break
                        continue
                    ok, frame = capture.read()
                    if not ok:
                        break
                    vector, _, person = self.source.process(frame)
                    vectors[index] = vector
                    people += bool(person)
        finally:
            capture.release()

        picks = [index for index in picks if index in vectors]
        result = {
            "frames": len(stamps),
            "processed": len(vectors),
            "seconds": round(stamps[-1] - stamps[0], 2) if stamps else 0.0,
            "person": bool(vectors) and people / len(vectors) >= MIN_PERSON_RATIO,
        }
        if len(stamps) < MIN_FRAMES or not result["person"]:
            result["processing_seconds"] = round(time.perf_counter() - started, 2)
            return result
        sequence = np.array([vectors[index] for index in picks], dtype=np.float32)
        top = self.demo.classify_sequence(self.predict, sequence, self.classes,
                                          self.centred)
        result["word"], result["confidence"] = top[0][0], round(top[0][1], 4)
        result["top"] = [[word, round(score, 4)] for word, score in top[:TOP_WORDS]]
        result["processing_seconds"] = round(time.perf_counter() - started, 2)
        return result


def make_handler(letters, words, words_error, verifier=None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            # L app Flutter en version web appelle depuis une autre origine.
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            """Le corps, ou None (reponse d erreur deja envoyee)."""
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = -1
            if length < 0:
                self._send(400, {"error": "Content-Length invalide"})
                return None
            if length > MAX_BODY_BYTES:
                self._send(413, {"error": f"corps trop gros (max {MAX_BODY_BYTES} octets)"})
                return None
            return self.rfile.read(length) if length else b""

        def _authorized(self):
            """Verifie le jeton Firebase ; sinon repond 401 / 403 et renvoie False."""
            if verifier is None:
                return True
            try:
                verifier.verify(self.headers.get("Authorization"))
                return True
            except AuthError as error:
                self._send(403 if error.forbidden else 401, {"error": str(error)})
                return False

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            if urlparse(self.path).path != "/health":
                self._send(404, {"error": "inconnu ; voir POST /letter, POST /word"})
                return
            self._send(200, {
                "ok": True,
                "letters": letters.description,
                "words": words.description if words else None,
                "words_error": words_error,
            })

        def do_POST(self):
            url = urlparse(self.path)
            if url.path not in ("/letter", "/word"):
                self._send(404, {"error": "inconnu ; voir POST /letter, POST /word"})
                return
            # Lire le corps avant de repondre 401 : sinon le client, encore en
            # train d envoyer, voit une connexion coupee au lieu du 401.
            body = self._body()
            if body is None or not self._authorized():
                return
            if url.path == "/letter":
                data = np.frombuffer(body, dtype=np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                if frame is None:
                    self._send(400, {"error": "corps attendu : une image JPEG ou PNG"})
                    return
                mirror = parse_qs(url.query).get("mirror", ["1"])[0] != "0"
                self._send(200, letters.recognize(frame, mirror=mirror))
            else:
                if words is None:
                    self._send(503, {"error": f"modele des mots non charge : {words_error}"})
                    return
                if not body:
                    self._send(400, {"error": "corps attendu : une video"})
                    return
                # OpenCV ne decode une video que depuis un fichier.
                handle, path = tempfile.mkstemp(suffix=".mp4")
                try:
                    with os.fdopen(handle, "wb") as stream:
                        stream.write(body)
                    result = words.recognize(path)
                finally:
                    os.remove(path)
                if result is None:
                    self._send(400, {"error": "video illisible (MP4 ou WebM attendu)"})
                else:
                    self._send(200, result)

        def log_message(self, format, *args):
            pass                     # une ligne par image noierait la console

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 pour un telephone sur le meme reseau ; "
                             "le serveur est alors joignable par tout ce reseau")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-words", action="store_true",
                        help="ne pas charger le modele des mots (GPU, ~1 min)")
    parser.add_argument("--firebase-project",
                        default=os.environ.get("SIGNIFY_FIREBASE_PROJECT"),
                        help="exiger un jeton Firebase de ce projet sur /letter et "
                             "/word (ex. signify-d70ad) ; env SIGNIFY_FIREBASE_PROJECT")
    parser.add_argument("--allowed-uids",
                        default=os.environ.get("SIGNIFY_ALLOWED_UIDS", ""),
                        help="uids Firebase autorises, separes par des virgules ; "
                             "vide = tout compte du projet ; env SIGNIFY_ALLOWED_UIDS")
    args = parser.parse_args()

    verifier = None
    allowed = [uid.strip() for uid in args.allowed_uids.split(",") if uid.strip()]
    if args.firebase_project:
        verifier = FirebaseTokenVerifier(args.firebase_project, allowed)
        print(f"Auth : jeton Firebase exige (projet {args.firebase_project}, "
              f"{f'{len(allowed)} uid(s) autorise(s)' if allowed else 'tout compte'})")
    else:
        if allowed:
            parser.error("--allowed-uids demande --firebase-project")
        print("Auth : AUCUNE (pas de --firebase-project) ; a reserver au poste local")

    letters = LetterRecognizer()
    print(f"Lettres : {letters.description}")
    words, words_error = None, "desactive (--no-words)" if args.no_words else None
    if not args.no_words:
        try:
            words = WordRecognizer()
            print(f"Mots : {words.description}")
        except (Exception, SystemExit) as error:
            words_error = f"{type(error).__name__}: {error}"
            print(f"Mots : NON CHARGES ({words_error}) ; /word repondra 503")

    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(letters, words, words_error, verifier))
    print(f"Pret : http://{args.host}:{args.port}  (POST /letter, POST /word ; "
          f"Ctrl+C pour arreter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        letters.close()


if __name__ == "__main__":
    main()
