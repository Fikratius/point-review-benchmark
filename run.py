"""End-to-end integration. All sample files are deleted on exit."""
import json
import os
from pathlib import Path
import tempfile

import cv2

from recording import Stop, fetch


def emit(**message):
    print(json.dumps(message, sort_keys=True, allow_nan=False), flush=True)


def check(file):
    cap = cv2.VideoCapture(str(file))
    try:
        if not cap.isOpened():
            raise Stop('decoder_failed')
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            if count > 90000:
                raise Stop('frame_cap')
        if count < 30 or abs(expected-count) > 2 or not 1 <= fps <= 120:
            raise Stop('bad_frame_count')
        emit(stage='decode',frames=count, fps=round(fps,3))
    finally:
        cap.release()


def main():
    cv2.setNumThreads(1)
    if os.environ.get('GITHUB_ACTIONS') != 'true' or os.environ.get('RUNNER_OS') != 'Linux':
        raise Stop('ci_required')
    identifier = os.environ.pop('BENCHMARK_RECORDING','')
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'clip.mp4'
        size = fetch(identifier,file)
        emit(stage='transfer',received_bytes=size)
        check(file)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        emit(stage='stop',reason=str(exc) if isinstance(exc,Stop) else type(exc).__name__)
        raise SystemExit(1) from None
