"""Compare the fast /word path with the original one on real recordings.

The server now (1) runs pose only on the frames resample() keeps and (2)
runs the person detector on 1 processed frame out of SIGNIFY_DETECT_EVERY.
(1) gives the exact same sequence; (2) can move keypoints a little. This
prints, per video, the time of each path, how far the features drifted and
whether the top-5 words changed.

In the container (word weights loaded, ~1 min):
    docker cp clip.mp4 signify-server:/tmp/clip.mp4
    docker exec signify-server python backend/check_word_speedup.py /tmp/clip.mp4
"""
import os
import sys
import time

import cv2
import numpy as np

sys.argv, videos = sys.argv[:1], sys.argv[1:]
if not videos:
    raise SystemExit(__doc__)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402

words = server.WordRecognizer()
print(words.description)
demo, source = words.demo, words.source


def original(path):
    """The previous recognize(): every frame, detector on every frame."""
    every, words.detector.every = words.detector.every, 1
    words.detector.reset()
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    samples, started = [], time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if stamp <= 0.0 and samples and fps > 0:
            stamp = len(samples) / fps
        samples.append((stamp, source.process(frame)[0]))
    capture.release()
    top = demo.classify(words.predict, samples, words.classes, words.centred)
    words.detector.every = every
    return time.perf_counter() - started, demo.resample(samples), top


def fast(path):
    """The new recognize(), with its own sequence captured for comparison."""
    captured = {}
    classify = demo.classify_sequence

    def spy(predict, sequence, classes, centred=False):
        captured["sequence"] = sequence
        return classify(predict, sequence, classes, centred)

    demo.classify_sequence = spy
    try:
        started = time.perf_counter()
        result = words.recognize(path)
        return time.perf_counter() - started, captured.get("sequence"), result
    finally:
        demo.classify_sequence = classify


for path in videos:
    words.recognize(path)                      # warm-up
    slow_s, slow_seq, slow_top = original(path)
    fast_s, fast_seq, result = fast(path)
    print(f"\n{path}: {result.get('frames')} frames, {result.get('processed')} processed")
    print(f"  original {slow_s:.2f}s -> fast {fast_s:.2f}s")
    if fast_seq is None:
        print(f"  no word (person={result.get('person')})")
        continue
    diff = np.abs(slow_seq - fast_seq)
    print(f"  feature drift: mean {diff.mean():.4f}, max {diff.max():.3f}, "
          f"frames with a value off by > 0.1: {(diff.max(axis=1) > 0.1).mean():.1%}")
    print(f"  original top5: {[(w, round(p, 3)) for w, p in slow_top]}")
    print(f"  fast     top5: {result['top']}")
    print(f"  same word: {slow_top[0][0] == result['word']}")
