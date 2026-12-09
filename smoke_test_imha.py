"""
smoke_test_imha.py
------------------
Smoke test for the IMHA models (v1.4.1): IMHA-PlantVillage-v1, IMHA-PlantDoc-v1, IMHA-PlantDoc-v2 (ResNet50
backbone, 1.4.1), IMHA-Apple-v1 and the `plantvillage_apple` dataset.

Run from OUTSIDE the project directory after installing the wheel:

    pip install dist/plantdoc_predictor-1.4.1-py3-none-any.whl
    cd C:\\Users\\Subham\\Desktop
    python "D:\\...\\smoke_test_imha.py"

Downloads the four checkpoints on first run (~120 MB). Prints PASS / FAIL; exit code 1 if any test fails.
"""

import sys

import numpy as np
from PIL import Image

PASS = "✓ PASS"
FAIL = "✗ FAIL"
results = []

MODELS = {  # model -> (dataset key, number of classes)
    "IMHA-PlantVillage-v1": ("plantvillage", 38),
    "IMHA-PlantDoc-v1": ("plantdoc", 27),
    "IMHA-PlantDoc-v2": ("plantdoc", 27),
    "IMHA-Apple-v1": ("plantvillage_apple", 4),
}


def check(label, fn):
    try:
        fn()
        print(f"  {PASS}  {label}")
        results.append(True)
    except Exception as e:
        print(f"  {FAIL}  {label}")
        print(f"         {type(e).__name__}: {e}")
        results.append(False)


print("\n[1] Registry")
import plantdoc_predictor
from plantdoc_predictor import GuardedPredictor, Predictor  # noqa: F401
from plantdoc_predictor.predictor import load_datasets, load_model_registry
from plantdoc_predictor.utils.label_parser import parse_label

DATASETS = load_datasets()
REG = {m["name"]: m for m in load_model_registry()}


def _version():
    assert plantdoc_predictor.__version__ == "1.4.1", plantdoc_predictor.__version__


def _models():
    for name, (ds, _) in MODELS.items():
        m = REG[name]
        assert m["dataset"] == ds and m["preprocessing"] == "bundle" and m["framework"] == "pytorch", m
        assert m["remote_model"].endswith(f"/imha_models/{name}.pth"), m["remote_model"]


def _dataset():
    d = DATASETS["plantvillage_apple"]
    assert d["default_model"] == "IMHA-Apple-v1" and d["num_classes"] == len(d["classes"]) == 4, d
    assert DATASETS["plantvillage"]["default_model"] == "rec_add_attention_v1"
    assert DATASETS["plantdoc"]["default_model"] == "plantdoc_loopmnv4_m_v1"


check("version is 1.4.1", _version)
check("4 IMHA models registered (pytorch, bundle, imha_models/)", _models)
check("dataset plantvillage_apple, other defaults unchanged", _dataset)

print("\n[2] Load + predict (random PIL image)")
rng = np.random.default_rng(0)
img = Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))
preds = {}


def _predict(name, n):
    def run():
        p = Predictor(model_name=name, verbose=False)
        assert len(p.backend.labels) == n, len(p.backend.labels)
        r = p.predict(img, top_k=3)
        assert r["model"] == name and r["label"] in p.backend.labels, r
        assert len(r["top_k"]) == 3 and sum(t["confidence"] for t in r["top_k"]) <= 1 + 1e-6
        assert 0 <= r["confidence"] <= 1
        preds[name] = p
    return run


for name, (_, n) in MODELS.items():
    check(f"{name}: {n} classes, top-3", _predict(name, n))


def _default():
    p = Predictor(dataset="plantvillage_apple", verbose=False)
    assert p.model_name == "IMHA-Apple-v1", p.model_name


check("Predictor(dataset='plantvillage_apple') -> IMHA-Apple-v1", _default)


def _deterministic():
    p = preds["IMHA-PlantVillage-v1"]
    a, b = p.predict(img, top_k=1), p.predict(img, top_k=1)
    assert a["label"] == b["label"] and abs(a["confidence"] - b["confidence"]) < 1e-6


check("same image -> same prediction (eval mode)", _deterministic)


def _labels():
    assert parse_label("Apple___Black_rot", "plantvillage_apple") == \
        {"crop": "Apple", "disease": "Black rot", "is_healthy": False}
    assert parse_label("Apple___healthy", "plantvillage_apple")["is_healthy"] is True


check("parse_label for plantvillage_apple labels", _labels)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
