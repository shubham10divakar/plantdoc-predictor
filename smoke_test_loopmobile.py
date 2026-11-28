"""
smoke_test_loopmobile.py
------------------------
Smoke test for the LoopMobileNetV4-M models (v1.3.0): 6 datasets (PlantDoc,
PlantVillage, Cassava, Plant Pathology 2020, PlantWild, Rice Leaf BD), with the
looped MobileNetV4-Conv-M and its entropy early exit.

Run from OUTSIDE the project directory after installing the wheel:

    pip install dist/plantdoc_predictor-1.3.0-py3-none-any.whl
    cd C:\\Users\\Subham\\Desktop
    python "D:\\...\\smoke_test_loopmobile.py"

Downloads the six checkpoints on first run (~215 MB). Prints PASS / FAIL;
exit code 1 if any test fails.
"""

import subprocess
import sys
import tempfile

PASS = "✓ PASS"
FAIL = "✗ FAIL"
results = []

MODELS = {                       # model -> (dataset key, number of classes)
    "plantdoc_loopmnv4_m_v1": ("plantdoc", 28),
    "plantvillage_loopmnv4_m_v1": ("plantvillage", 38),
    "cassava_loopmnv4_m_v1": ("cassava", 5),
    "plant_pathology_2020_loopmnv4_m_v1": ("plant_pathology_2020", 4),
    "plantwild_loopmnv4_m_v1": ("plantwild", 89),
    "rice_leaf_bd_loopmnv4_m_v1": ("rice_leaf_bd", 6),
}
NEW_DATASETS = ["cassava", "plant_pathology_2020", "plantwild", "rice_leaf_bd"]


def check(label, fn):
    try:
        fn()
        print(f"  {PASS}  {label}")
        results.append(True)
    except Exception as e:
        print(f"  {FAIL}  {label}")
        print(f"         {type(e).__name__}: {e}")
        results.append(False)


# ---------------------------------------------------------------------------
print("\n[1] Registry")

import plantdoc_predictor
from plantdoc_predictor import Predictor, GuardedPredictor, list_datasets, list_available_models  # noqa: F401
from plantdoc_predictor.predictor import load_datasets, load_model_registry
from plantdoc_predictor.utils.label_parser import parse_label

DATASETS = load_datasets()
REG = {m["name"]: m for m in load_model_registry()}


def _version():
    assert plantdoc_predictor.__version__ == "1.3.0", plantdoc_predictor.__version__


def _models():
    for name, (ds, _) in MODELS.items():
        assert name in REG, f"{name} missing"
        m = REG[name]
        assert m["dataset"] == ds and m["preprocessing"] == "bundle" and m["framework"] == "pytorch", m
        assert "/loopmobilenetv4_models/" in m["remote_model"], m["remote_model"]


def _datasets():
    keys = list_datasets()
    for k in NEW_DATASETS + ["plantvillage", "plantdoc", "rice"]:
        assert k in keys, f"'{k}' not in datasets: {keys}"
    for k in NEW_DATASETS:
        d = DATASETS[k]
        assert d["default_model"] == f"{k}_loopmnv4_m_v1", d["default_model"]
        assert d["num_classes"] == len(d["classes"]) == MODELS[d["default_model"]][1]
    assert DATASETS["plantdoc"]["default_model"] == "plantdoc_loopmnv4_m_v1"
    assert DATASETS["plantvillage"]["default_model"] == "rec_add_attention_v1", "plantvillage default changed"


def _old_models():
    assert len([m for m in REG.values() if m.get("dataset") == "rice"]) == 7, "rice models changed"
    assert "plantdoc_efficientformerv2_s2_v1" in REG and "rec_add_attention_v1" in REG


check("version is 1.3.0", _version)
check("6 loop models registered (dataset, bundle preprocessing, HF folder)", _models)
check("4 new datasets with loop defaults; plantdoc default = loop; plantvillage default unchanged", _datasets)
check("existing rice / plantdoc / plantvillage models intact", _old_models)

# ---------------------------------------------------------------------------
print("\n[2] Label parsing")


def _parse_all():
    for k in NEW_DATASETS:
        for c in DATASETS[k]["classes"]:
            p = parse_label(c, dataset=k)
            assert p["crop"], (k, c, p)


def _parse_examples():
    assert parse_label("Healthy", dataset="cassava") == {"crop": "Cassava", "disease": None, "is_healthy": True}
    assert parse_label("Healthy", dataset="rice_leaf_bd")["crop"] == "Rice"
    assert parse_label("rust") == {"crop": "Apple", "disease": "Rust", "is_healthy": False}
    assert parse_label("tomato late blight") == {"crop": "Tomato", "disease": "Late blight", "is_healthy": False}
    assert parse_label("bell pepper leaf") == {"crop": "Bell pepper", "disease": None, "is_healthy": True}
    assert parse_label("Apple___healthy") == {"crop": "Apple", "disease": None, "is_healthy": True}
    assert parse_label("Tomato_leaf_late_blight")["crop"] == "Tomato"


check("every class of the 4 new datasets parses to a crop", _parse_all)
check("dataset-specific, PlantWild, PlantVillage and PlantDoc examples", _parse_examples)

# ---------------------------------------------------------------------------
print("\n[3] Dummy test image")
dummy_path = None


def _dummy():
    global dummy_path
    from PIL import Image
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    Image.new("RGB", (300, 260), color=(40, 130, 50)).save(tmp.name)
    dummy_path = tmp.name


check("Create 300x260 green JPG", _dummy)

# ---------------------------------------------------------------------------
print("\n[4] Load + predict every loop model")


def _predict(name):
    def run():
        ds, n_cls = MODELS[name]
        p = Predictor(model_name=name, verbose=False)
        assert len(p.backend.labels) == n_cls, len(p.backend.labels)
        if "classes" in DATASETS[ds]:          # plantvillage's registry entry has no class list
            assert p.backend.labels == DATASETS[ds]["classes"], "labels differ from the registry"
        else:
            assert all(parse_label(c)["crop"] for c in p.backend.labels)
        r = p.predict(dummy_path, top_k=3)
        assert r["label"] in p.backend.labels and isinstance(r["confidence"], float)
        assert r["passes"] in (1, 2, 3), r.get("passes")
        assert len(r["top_k"]) == 3 and r["top_k"][0]["label"] == r["label"]
        full = p.predict(dummy_path, top_k=n_cls)["top_k"]
        assert abs(sum(x["confidence"] for x in full) - 1) < 1e-4
        print(f"         → {r['label']}  ({r['confidence']:.2%}, {r['passes']} pass(es))")
    return run


for name in MODELS:
    check(f"{name}: labels, top-3, passes, probabilities sum to 1", _predict(name))


def _dataset_default():
    p = Predictor(dataset="cassava", verbose=False)
    assert p.model_name == "cassava_loopmnv4_m_v1" and p.model_dataset == "cassava"


def _same_as_pil():
    from PIL import Image
    p = Predictor(model_name="plant_pathology_2020_loopmnv4_m_v1", verbose=False)
    a, b = p.predict(dummy_path), p.predict(Image.open(dummy_path))
    assert a["label"] == b["label"] and abs(a["confidence"] - b["confidence"]) < 1e-5


check("Predictor(dataset='cassava') resolves to the loop model, model_dataset set", _dataset_default)
check("PIL input gives the same result as a path", _same_as_pil)

# ---------------------------------------------------------------------------
print("\n[5] CLI")


def _cli(*args):
    return subprocess.run(["plantdoc"] + list(args), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _cli_datasets():
    r = _cli("datasets")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    for k in NEW_DATASETS:
        assert k in r.stdout, k


def _cli_predict():
    r = _cli("predict", dummy_path, "--dataset", "rice_leaf_bd")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert "rice_leaf_bd_loopmnv4_m_v1" in r.stdout


check("plantdoc datasets lists the 4 new datasets", _cli_datasets)
check("plantdoc predict --dataset rice_leaf_bd uses the loop model", _cli_predict)

# ---------------------------------------------------------------------------
import os  # noqa: E402

if dummy_path and os.path.exists(dummy_path):
    os.unlink(dummy_path)

total, passed = len(results), sum(results)
print(f"\n{'=' * 40}")
print(f"  {passed}/{total} tests passed", end="")
print("  |  all good" if passed == total else f"  |  {total - passed} FAILED")
print(f"{'=' * 40}\n")
sys.exit(0 if passed == total else 1)
