"""Automatic segmentation model selection and fine-tuning."""
import json
from pathlib import Path

MIN_LOCAL_FREE_GIB = 32
DEFAULT_FINE_EPOCHS = 200
EFFECTIVE_BATCH = 8


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)
