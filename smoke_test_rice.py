"""
smoke_test_rice.py
------------------
Smoke test for the Rice dataset feature + the dataset-selection API (v1.1.0).

Run from OUTSIDE the project directory after installing the wheel:

    pip install dist/plantdoc_predictor-1.1.0-py3-none-any.whl
    cd C:\\Users\\Subham\\Desktop
    python "D:\\...\\smoke_test_rice.py"

Downloads a couple of rice checkpoints on first run. Prints PASS / FAIL;
exit code 1 if any test fails.
"""

import sys
import os
import tempfile
import subprocess

PASS = "✓ PASS"
FAIL = "✗ FAIL"
results = []

RICE_CLASSES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Rice Leaf",
    "Leaf Blast",
    "Leaf scald",
    "Sheath Blight",
]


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
# 1. Imports + dataset discovery
# ---------------------------------------------------------------------------
print("\n[1] Dataset discovery API")

from plantdoc_predictor import Predictor, list_datasets, list_available_models
from plantdoc_predictor.predictor import load_datasets, load_model_registry


def _list_datasets_returns_rice():
    keys = list_datasets()
    assert "rice" in keys, f"'rice' not in datasets: {keys}"
    assert "plantvillage" in keys, f"'plantvillage' not in datasets: {keys}"


def _rice_dataset_metadata():
    ds = load_datasets()["rice"]
    assert ds["num_classes"] == 6, ds["num_classes"]
    assert ds["default_model"] == "rice_swin_base_v1", ds["default_model"]


def _registry_merged():
    models = load_model_registry()
    names = [m["name"] for m in models]
    rice = [m for m in models if m.get("dataset") == "rice"]
    assert len(rice) == 7, f"expected 7 rice models, got {len(rice)}"
    assert "rec_add_attention_v1" in names, "plantvillage models missing after merge"
    assert "rice_swin_base_v1" in names, "rice models missing after merge"


def _list_available_filter():
    rice = list_available_models(dataset="rice")
    assert len(rice) == 7, f"expected 7, got {len(rice)}"
    assert all(n.startswith("rice_") for n in rice), rice


check("list_datasets() includes rice + plantvillage", _list_datasets_returns_rice)
check("rice dataset metadata: 6 classes, swin_base default", _rice_dataset_metadata)
check("registry merges plantvillage + rice (7 rice models)", _registry_merged)
check("list_available_models(dataset='rice') returns 7 rice models", _list_available_filter)

# ---------------------------------------------------------------------------
# 2. Dummy image
# ---------------------------------------------------------------------------
print("\n[2] Dummy test image")

dummy_path = None


def _create_dummy_image():
    global dummy_path
    from PIL import Image
    img = Image.new("RGB", (256, 256), color=(34, 139, 34))
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name)
    dummy_path = tmp.name


check("Create 256x256 green JPG", _create_dummy_image)

# ---------------------------------------------------------------------------
# 3. Rice default model via dataset= (Swin-Base, MLP-head checkpoint)
# ---------------------------------------------------------------------------
print("\n[3] Predictor(dataset='rice') — default model")

rice_pred = None


def _load_rice_default():
    global rice_pred
    rice_pred = Predictor(dataset="rice", verbose=False)
    assert rice_pred.model_name == "rice_swin_base_v1", rice_pred.model_name


def _rice_predict():
    result = rice_pred.predict(dummy_path)
    assert "label" in result and "confidence" in result
    assert isinstance(result["confidence"], float)
    assert result["label"] in RICE_CLASSES, f"unexpected label {result['label']}"
    print(f"         → {result['label']}  ({result['confidence']:.2%})")


def _rice_labels_from_checkpoint():
    labels = rice_pred.backend.labels
    assert len(labels) == 6, f"expected 6 labels, got {len(labels)}"
    assert set(labels) == set(RICE_CLASSES), f"labels mismatch: {labels}"
    print(f"         → labels: {labels}")


def _rice_predict_top_k():
    result = rice_pred.predict(dummy_path, top_k=3)
    assert "top_k" in result and len(result["top_k"]) == 3
    confs = [r["confidence"] for r in result["top_k"]]
    assert confs == sorted(confs, reverse=True), "top_k not sorted"


check("Predictor(dataset='rice') resolves to rice_swin_base_v1", _load_rice_default)
check("rice predict() returns a valid rice class", _rice_predict)
check("labels derived from checkpoint class_to_idx (6 classes)", _rice_labels_from_checkpoint)
check("rice predict(top_k=3) returns sorted list", _rice_predict_top_k)

# ---------------------------------------------------------------------------
# 4. Explicit rice model by name (different backbone family)
# ---------------------------------------------------------------------------
print("\n[4] Explicit rice model by name (densenet121)")


def _load_rice_densenet():
    p = Predictor(model_name="rice_densenet121_v1", verbose=False)
    result = p.predict(dummy_path)
    assert result["label"] in RICE_CLASSES
    assert len(p.backend.labels) == 6
    print(f"         → {result['label']}  ({result['confidence']:.2%})")


check("Predictor(model_name='rice_densenet121_v1') loads + predicts", _load_rice_densenet)

# ---------------------------------------------------------------------------
# 5. Global default (nothing specified) still resolves to plantvillage
# ---------------------------------------------------------------------------
print("\n[5] Global default → plantvillage")


def _default_dataset_is_plantvillage():
    from plantdoc_predictor.predictor import _resolve_default_model, DEFAULT_DATASET
    assert DEFAULT_DATASET == "plantvillage"
    assert _resolve_default_model("plantvillage") == "rec_add_attention_v1"


check("nothing specified resolves to plantvillage default", _default_dataset_is_plantvillage)

# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------
print("\n[6] CLI")


def _run_cli(*args):
    return subprocess.run(["plantdoc"] + list(args), capture_output=True, text=True)


def _cli_datasets():
    r = _run_cli("datasets")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert "rice" in r.stdout and "plantvillage" in r.stdout
    assert "rice_swin_base_v1" in r.stdout


def _cli_models_filter():
    r = _run_cli("models", "--dataset", "rice")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert "rice_swin_base_v1" in r.stdout
    assert "mobilenetv2_v1" not in r.stdout, "filter leaked plantvillage models"


def _cli_predict_dataset():
    r = _run_cli("predict", dummy_path, "--dataset", "rice")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr}"
    assert "rice_swin_base_v1" in r.stdout


check("plantdoc datasets lists rice + plantvillage", _cli_datasets)
check("plantdoc models --dataset rice filters correctly", _cli_models_filter)
check("plantdoc predict --dataset rice uses rice default", _cli_predict_dataset)

# ---------------------------------------------------------------------------
# Cleanup + summary
# ---------------------------------------------------------------------------
if dummy_path and os.path.exists(dummy_path):
    os.unlink(dummy_path)

total = len(results)
passed = sum(results)
failed = total - passed

print(f"\n{'='*40}")
print(f"  {passed}/{total} tests passed", end="")
print("  |  all good" if not failed else f"  |  {failed} FAILED")
print(f"{'='*40}\n")

sys.exit(0 if failed == 0 else 1)
