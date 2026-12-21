"""Hold an album cover between your hands.
Q = quit, N = next cover, or pinch thumb + index to switch.
Put your cover images in a 'covers' folder next to this file.
"""
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).parent
MODEL = HERE / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def load_covers():
    covers = []
    folder = HERE / "covers"
    folder.mkdir(exist_ok=True)
    for path in sorted(folder.iterdir()):
        # imdecode also handles non-English file paths on Windows
        data = np.fromfile(path, np.uint8) if path.is_file() else None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None and data.size else None
        if img is not None:
            covers.append(cv2.resize(img, (600, 600)))
    if not covers:  # placeholders so it runs with no images
        for i, color in enumerate([(60, 20, 220), (180, 90, 30), (60, 140, 40)]):
            img = np.full((600, 600, 3), color, np.uint8)
            cv2.putText(img, f"COVER {i + 1}", (110, 320),
                        cv2.FONT_HERSHEY_DUPLEX, 2.5, (255, 255, 255), 4)
            covers.append(img)
    return covers


def draw_cover(frame, cover, center, size, angle):
    h, w = frame.shape[:2]
    half = cover.shape[0] / 2
    M = cv2.getRotationMatrix2D((half, half), -angle, size / cover.shape[0])
    M[0, 2] += center[0] - half
    M[1, 2] += center[1] - half
    warped = cv2.warpAffine(cover, M, (w, h))
    mask = cv2.warpAffine(np.full(cover.shape[:2], 255, np.uint8), M, (w, h))
    frame[mask > 127] = warped[mask > 127]

    s = cover.shape[0]
    corners = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32)
    box = cv2.transform(corners[None], M)[0].astype(int)
    cv2.polylines(frame, [box], True, (0, 255, 0), 2)


def main():
    if not MODEL.exists():
        print("Downloading hand tracking model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    covers = load_covers()
    index, was_pinching, smooth = 0, False, None

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    start = time.monotonic()

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        while cam.isOpened():
            ok, frame = cam.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = tracker.detect_for_video(
                image, int((time.monotonic() - start) * 1000))

            hands = [np.array([(p.x * w, p.y * h) for p in hand])
                     for hand in result.hand_landmarks]

            # pinch = thumb tip (4) close to index tip (8), relative to hand size
            pinching = any(np.linalg.norm(p[4] - p[8]) <
                           0.3 * np.linalg.norm(p[0] - p[9]) for p in hands)
            if pinching and not was_pinching:
                index = (index + 1) % len(covers)
            was_pinching = pinching

            if len(hands) == 2:
                left, right = sorted((p[9] for p in hands), key=lambda c: c[0])
                dx, dy = right - left
                target = np.array([*(left + right) / 2,
                                   math.hypot(dx, dy) * 0.75,
                                   math.degrees(math.atan2(dy, dx))])
                # smoothing to stop jitter
                smooth = target if smooth is None else smooth * 0.6 + target * 0.4
                cx, cy, size, angle = smooth
                draw_cover(frame, covers[index], (cx, cy), max(size, 10), angle)
            else:
                smooth = None

            cv2.imshow("Hand Album", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                index = (index + 1) % len(covers)

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
