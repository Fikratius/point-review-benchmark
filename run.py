"""One controlled integration. Fitted coefficients and all media stay ephemeral."""
import json
import os
from pathlib import Path
import tempfile

import cv2

from recording import Stop, fetch
from learn import compare, examples


def emit(**message):
    print(json.dumps(message, sort_keys=True, allow_nan=False), flush=True)


def inspect(identifier, split, tmp):
    file = Path(tmp)/(split+'.mp4')
    size = fetch(identifier,file)
    emit(stage='transfer',split=split,received_bytes=size)
    dataset, signatures, stats = examples(file)
    emit(stage='decode',split=split,**stats)
    return dataset, signatures


def main():
    cv2.setNumThreads(1)
    if os.environ.get('GITHUB_ACTIONS') != 'true' or os.environ.get('RUNNER_OS') != 'Linux':
        raise Stop('ci_required')
    train_id = os.environ.pop('BENCHMARK_RECORDING','')
    val_id = os.environ.pop('VALIDATION_RECORDING','')
    with tempfile.TemporaryDirectory() as tmp:
        train, a = inspect(train_id,'train',tmp)
        if not val_id:
            raise Stop('validation_required')
        if train_id == val_id:
            raise Stop('same_source')
        val, b = inspect(val_id,'validation',tmp)
        if not a or not b or len(a & b) > .05*min(len(a),len(b)):
            raise Stop('duplicate_or_invalid_frames')
        _,result = compare(train,val)
        emit(stage='comparison',**result)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        emit(stage='stop',reason=str(exc) if isinstance(exc,Stop) else type(exc).__name__)
        raise SystemExit(1) from None
