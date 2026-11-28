"""
smoke_test_plantdoc.py
----------------------
Smoke test for the PlantDoc dataset (v1.3.0): the LoopMobileNetV4-M default and the
frozen-backbone + MLP-head checkpoints (EfficientFormerV2-S2, MobileNetV4-Conv-M).

Run from OUTSIDE the project directory after installing the wheel:

    pip install dist/plantdoc_predictor-1.3.0-py3-none-any.whl
    cd C:\\Users\\Subham\\Desktop
    python "D:\\...\\smoke_test_plantdoc.py"

Optional: set PLANTDOC_TEST_DIR to PlantDoc's official test folder
(<dir>/<class>/*.jpg) to also check that accuracy matches the registry.

Downloads the three PlantDoc checkpoints on first run (~130 MB). Prints PASS / FAIL;
exit code 1 if any test fails.
"""

import os
import subprocess
import sys
import tempfile

PASS = "✓ PASS"
FAIL = "✗ FAIL"
results = []

DEFAULT_MODEL = "plantdoc_loopmnv4_m_v1"
EFF_MODEL = "plantdoc_efficientformerv2_s2_v1"
LIGHT_MODEL = "plantdoc_mobilenetv4_conv_m_v1"
ALL_MODELS = sorted([DEFAULT_MODEL, EFF_MODEL, LIGHT_MODEL])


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
# 1. Dataset discovery
# ---------------------------------------------------------------------------
print("\n[1] Dataset discovery API")

import plantdoc_predictor
from plantdoc_predictor import Predictor, BatchPredictor, list_datasets, list_available_models
from plantdoc_predictor.predictor import load_datasets, load_model_registry
from plantdoc_predictor.utils.label_parser import parse_label, PLANTDOC_LABELS

PLANTDOC_CLASSES = load_datasets().get("plantdoc", {}).get("classes", [])


def _version():
    assert plantdoc_predictor.__version__ == "1.3.0", plantdoc_predictor.__version__


def _datasets():
    keys = list_datasets()
    for k in ("plantdoc", "plantvillage", "rice"):
        assert k in keys, f"'{k}' not in datasets: {keys}"


def _metadata():
    ds = load_datasets()["plantdoc"]
    assert ds["num_classes"] == 28 == len(ds["classes"]), ds["num_classes"]
    assert ds["default_model"] == DEFAULT_MODEL, ds["default_model"]


def _registry():
    models = load_model_registry()
    pd = [m["name"] for m in models if m.get("dataset") == "plantdoc"]
    assert sorted(pd) == ALL_MODELS, pd
    assert len([m for m in models if m.get("dataset") == "rice"]) == 7, "rice models changed"
    assert "rec_add_attention_v1" in [m["name"] for m in models], "plantvillage models missing"


def _filter():
    names = list_available_models(dataset="plantdoc")
    assert sorted(names) == ALL_MODELS, names


check("version is 1.3.0", _version)
check("list_datasets() includes plantdoc + plantvillage + rice", _datasets)
check("plantdoc metadata: 28 classes, loopmnv4_m default", _metadata)
check("registry: 3 plantdoc models, rice + plantvillage intact", _registry)
check("list_available_models(dataset='plantdoc') returns the 3 models", _filter)

# ---------------------------------------------------------------------------
# 2. Label parsing for PlantDoc names
# ---------------------------------------------------------------------------
print("\n[2] PlantDoc label parsing")


def _parse_all():
    assert set(PLANTDOC_LABELS) == set(PLANTDOC_CLASSES), "lookup table != registry classes"
    for c in PLANTDOC_CLASSES:
        p = parse_label(c)
        assert p["crop"], c


def _parse_examples():
    assert parse_label("Tomato_leaf") == {"crop": "Tomato", "disease": None, "is_healthy": True}
    assert parse_label("Tomato_leaf_late_blight") == {"crop": "Tomato", "disease": "Late blight", "is_healthy": False}
    assert parse_label("grape_leaf_black_rot")["crop"] == "Grape"
    # PlantVillage format still works
    assert parse_label("Apple___healthy") == {"crop": "Apple", "disease": None, "is_healthy": True}


check("every PlantDoc class parses to a crop", _parse_all)
check("healthy / diseased / PlantVillage examples parse correctly", _parse_examples)

# ---------------------------------------------------------------------------
# 3. Dummy image
# ---------------------------------------------------------------------------
print("\n[3] Dummy test image")
dummy_path = None


def _dummy():
    global dummy_path
    from PIL import Image
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    Image.new("RGB", (320, 256), color=(34, 139, 34)).save(tmp.name)
    dummy_path = tmp.name


check("Create 320x256 green JPG", _dummy)

# ---------------------------------------------------------------------------
# 4. Default model via dataset=
# ---------------------------------------------------------------------------
print("\n[4] Predictor(dataset='plantdoc') — default model")
pred = None


def _load_default():
    global pred
    pred = Predictor(dataset="plantdoc", verbose=False)
    assert pred.model_name == DEFAULT_MODEL, pred.model_name


def _labels():
    labels = pred.backend.labels
    assert labels == PLANTDOC_CLASSES, f"labels differ from registry: {labels[:3]}..."


def _predict():
    r = pred.predict(dummy_path)
    assert r["label"] in PLANTDOC_CLASSES and isinstance(r["confidence"], float)
    print(f"         → {r['label']}  ({r['confidence']:.2%})")


def _top_k():
    r = pred.predict(dummy_path, top_k=5)
    confs = [x["confidence"] for x in r["top_k"]]
    assert len(confs) == 5 and confs == sorted(confs, reverse=True)
    assert abs(sum(pred.predict(dummy_path, top_k=28)["top_k"][i]["confidence"] for i in range(28)) - 1) < 1e-4


def _pil():
    from PIL import Image
    a = pred.predict(dummy_path)
    b = pred.predict(Image.open(dummy_path))
    assert a["label"] == b["label"] and abs(a["confidence"] - b["confidence"]) < 1e-5


check("Predictor(dataset='plantdoc') resolves to loopmnv4_m", _load_default)
check("28 labels read from the checkpoint, in registry order", _labels)
check("predict() returns a PlantDoc class", _predict)
check("predict(top_k=5) sorted; all 28 probabilities sum to 1", _top_k)
check("PIL image input gives the same result as a path", _pil)

# ---------------------------------------------------------------------------
# 5. Lightweight model by name + batch
# ---------------------------------------------------------------------------
print("\n[5] Frozen-backbone models by name + BatchPredictor")


def _by_name(name):
    def run():
        p = Predictor(model_name=name, verbose=False)
        r = p.predict(dummy_path)
        assert r["label"] in PLANTDOC_CLASSES
        print(f"         → {r['label']}  ({r['confidence']:.2%})")
    return run


def _batch():
    b = BatchPredictor(dataset="plantdoc", verbose=False)
    rs = b.run([dummy_path, dummy_path])
    assert len(rs) == 2, rs


check(f"Predictor(model_name='{EFF_MODEL}') loads + predicts", _by_name(EFF_MODEL))
check(f"Predictor(model_name='{LIGHT_MODEL}') loads + predicts", _by_name(LIGHT_MODEL))
check("BatchPredictor(dataset='plantdoc').run() on 2 images", _batch)

# ---------------------------------------------------------------------------
# 6. Accuracy on PlantDoc's official test set (optional)
# ---------------------------------------------------------------------------
test_dir = os.environ.get("PLANTDOC_TEST_DIR")
if test_dir:
    print(f"\n[6] Accuracy on {test_dir}")
    reg = {m["name"]: m for m in load_model_registry()}

    def _accuracy(name):
        def run():
            p = Predictor(model_name=name, verbose=False)
            n = ok = 0
            for cls in sorted(os.listdir(test_dir)):
                d = os.path.join(test_dir, cls)
                for f in sorted(os.listdir(d)):
                    n += 1
                    ok += p.predict(os.path.join(d, f))["label"] == cls
            acc = ok / n
            print(f"         → {ok}/{n} = {acc:.2%} (registry {reg[name]['accuracy']:.2%})")
            assert abs(acc - reg[name]["accuracy"]) < 0.005, "accuracy differs from training"
        return run

    for name in ALL_MODELS:
        check(f"{name} matches its training test accuracy", _accuracy(name))
else:
    print("\n[6] Accuracy check skipped (set PLANTDOC_TEST_DIR to run it)")

# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------
print("\n[7] CLI")


def _cli(*args):
    return subprocess.run(["plantdoc"] + list(args), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _cli_datasets():
    r = _cli("datasets")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert "plantdoc" in r.stdout and DEFAULT_MODEL in r.stdout


def _cli_models():
    r = _cli("models", "--dataset", "plantdoc")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert all(m in r.stdout for m in ALL_MODELS)
    assert "rice_swin_base_v1" not in r.stdout, "filter leaked rice models"


def _cli_predict():
    r = _cli("predict", dummy_path, "--dataset", "plantdoc")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert DEFAULT_MODEL in r.stdout


check("plantdoc datasets lists plantdoc", _cli_datasets)
check("plantdoc models --dataset plantdoc filters correctly", _cli_models)
check("plantdoc predict --dataset plantdoc uses the plantdoc default", _cli_predict)

# ---------------------------------------------------------------------------
if dummy_path and os.path.exists(dummy_path):
    os.unlink(dummy_path)

total, passed = len(results), sum(results)
print(f"\n{'=' * 40}")
print(f"  {passed}/{total} tests passed", end="")
print("  |  all good" if passed == total else f"  |  {total - passed} FAILED")
print(f"{'=' * 40}\n")
sys.exit(0 if passed == total else 1)
