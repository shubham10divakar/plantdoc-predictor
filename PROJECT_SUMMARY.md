# PlantDoc Predictor — Project Summary

## What It Is

**plantdoc-predictor** is a Python library for plant disease detection from leaf images. It wraps 20+ pre-trained deep learning models (Keras/TensorFlow and PyTorch) behind a unified, research-friendly API — so you can drop in a model, run inference, extract features, or benchmark architectures without rebuilding the scaffolding each time.

- **PyPI:** `pip install plantdoc-predictor`
- **Version:** 1.4.0
- **Datasets:** PlantVillage (38 classes, 14 crops), PlantDoc (28 classes of in-the-field photos, 13 crops, 1.2.0+), Rice (6 classes, 1.1.0+), Cassava (5), Plant Pathology 2020 (4, apple), PlantWild (89) and Rice Leaf BD (6) (1.3.0+), PlantVillage Apple (4, 1.4.0+)
- **Models hosted on:** Hugging Face (auto-downloaded and cached in `~/.plantdoc/`)

---

## Current Features

### 1. Single-Image Prediction

Accepts a **file path or a PIL Image** — works with Streamlit, FastAPI, and any in-memory pipeline.

```python
from plantdoc_predictor import Predictor
from PIL import Image

p = Predictor(model_name="convnext_small_v1")

# File path
result = p.predict("leaf.jpg")

# PIL Image (Streamlit, FastAPI, in-memory)
pil_img = Image.open(uploaded_file)
result = p.predict(pil_img)

# {"model": "convnext_small_v1", "label": "Apple___Apple_scab", "confidence": 0.98}

# Top-K — adds a ranked 'top_k' list, top-1 keys unchanged
result = p.predict("leaf.jpg", top_k=3)
# {
#   "model": "convnext_small_v1",
#   "label": "Apple___Apple_scab",
#   "confidence": 0.98,
#   "top_k": [
#     {"label": "Apple___Apple_scab",        "confidence": 0.98},
#     {"label": "Apple___Cedar_apple_rust",   "confidence": 0.01},
#     {"label": "Apple___Black_rot",          "confidence": 0.005}
#   ]
# }
```

### 2. Pre-trained Model Registry (20 Models)

| Architecture | Best Accuracy | Notes |
|---|---|---|
| Recursive Additive Attention v1 | 99.70% | Published IEEE research, custom attention |
| DenseNet169 v1 | 99.68% | |
| ConvNeXt Small v1 | 99.50% | |
| Vision Transformer (ViT Base/Large/Small/Tiny) | ~99.1% | PyTorch/timm backend |
| Swin Transformer (Base/Tiny) | ~99.1% | PyTorch/timm backend |
| ConvNeXt (Base/Tiny) | ~99.1% | |
| DenseNet (121/210) | 98.68–99.0% | |
| VGG16 / VGG19 | 96.8–98.98% | |
| InceptionV3 | 98.2% | |
| ResNet50 | 97.8% | |
| EfficientNetB50 | 97.8% | |
| MobileNetV2 | 96.8% | Edge-optimized |
| AlexNet v1 | 92.8% | Baseline |

### 3. Custom Model Support

```python
p = Predictor(model_path="my_model.h5", label_path="labels.json")
```

### 4. Batch Processing + Export

Accepts file paths, PIL Images, or a mix of both.

```python
from plantdoc_predictor import BatchPredictor

bp = BatchPredictor(model_name="densenet169_v1")
results = bp.run(["img1.jpg", "img2.jpg", "img3.jpg"])          # top-1
results = bp.run(["img1.jpg", "img2.jpg", "img3.jpg"], top_k=3) # top-3 per image

# Mix of paths and PIL Images
pil_imgs = [Image.open(f) for f in uploaded_files]
results = bp.run(pil_imgs)

bp.export_csv(results, "results.csv")
bp.export_json(results, "results.json")
```

### 5. Model Inspection

```python
p.get_model()          # Full Keras or PyTorch model object
p.get_weights()        # List of numpy arrays
p.get_weights_info()   # Dict of layer name → weight shape
p.list_layers()        # All layer names
p.summary()            # Architecture + metadata printout
```

### 6. Feature Extraction (Intermediate Layers)

```python
features = p.extract_features("leaf.jpg", layer_name="dense_2")
# Returns numpy array of activations — ready for downstream ML
```

### 7. Dual-Framework Backend

- **Keras/TensorFlow** — classical CNNs (VGG, ResNet, DenseNet, InceptionV3, EfficientNet, MobileNet, ConvNeXt, custom attention)
- **PyTorch via timm** — Vision Transformers (ViT), Swin Transformers

### 8. Per-Model Preprocessing

Automatic preprocessing selection per model:
- Standard rescale (`/ 255`)
- EfficientNet preprocessing
- ConvNeXt preprocessing
- ImageNet normalization (PyTorch models)

### 9. Supported Classes

38 disease/health classes across 14 crops: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.

---

## Changelog

### v1.4.0 — IMHA (CVIP 2026), new dataset `plantvillage_apple`
- **3 IMHA models** (`models/imha_registry.json`, weights in `imha_models/` on Hugging Face): Interacting Multi-Head Attention, 1.7M params, residual-SE multi-scale CNN + 4 entropy-guided heads refined over 3 iterations. Model code `imha.py` (copied from the research repo); bundle format `imha_v1` loaded by `PyTorchBackend`. Test accuracy:
  - `IMHA-PlantVillage-v1`: PlantVillage 98.2 %, macro-F1 97.3 (PlantVillage default unchanged)
  - `IMHA-Apple-v1`: **new dataset `plantvillage_apple`** (PlantVillage Apple___* classes), 98.4 %, macro-F1 97.3, its default
  - `IMHA-PlantDoc-v1`: PlantDoc 27 classes (spider mites dropped), 35.7 %, macro-F1 31.6 (PlantDoc default unchanged)
- `smoke_test_imha.py`

### v1.3.0 — LoopMobileNetV4-M, 4 new datasets
- **6 LoopMobileNetV4-M models** (`models/loopmobile_registry.json`, weights in `loopmobilenetv4_models/` on Hugging Face). Each is MobileNetV4-Conv-Medium, 8.6M params, fine-tuned end-to-end. Its stages 2–4 loop up to 3 times with shared weights, one BatchNorm set per pass and a top-down feedback path. An entropy early exit stops each image at the first pass with normalised entropy < `tau`, where `tau` was picked on the validation set. Test accuracy with the exit on:
  - `plantdoc_loopmnv4_m_v1`: PlantDoc 69.8 %, macro-F1 66.0, **new PlantDoc default** (was `plantdoc_efficientformerv2_s2_v1`, still available)
  - `plantvillage_loopmnv4_m_v1`: PlantVillage 99.6 %, macro-F1 99.4 (PlantVillage default unchanged)
  - `cassava_loopmnv4_m_v1`: **new dataset `cassava`**, 5 classes, 85.5 %, macro-F1 73.9
  - `plant_pathology_2020_loopmnv4_m_v1`: **new dataset `plant_pathology_2020`** (apple, 4 classes), 96.0 %, macro-F1 90.2
  - `plantwild_loopmnv4_m_v1`: **new dataset `plantwild`**, 89 classes, 68.2 %, macro-F1 64.3
  - `rice_leaf_bd_loopmnv4_m_v1`: **new dataset `rice_leaf_bd`**, 6 classes, 89.5 %, macro-F1 88.1. This is not the same dataset as `rice`, and the class lists differ.
- **`PyTorchBackend`** reads `format: "loopmobile_v1"` bundles. The model code is `plantdoc_predictor/loop_mobile.py`, copied unchanged from the research repo. `predict()` adds `passes` (1–3), the number of loop passes the image used.
- **Label parsing:** `parse_label(label, dataset=None)` has tables for Cassava, Plant Pathology 2020 and Rice Leaf BD, plus a rule for PlantWild (`'<crop> leaf'` = healthy). `GuardedPredictor` passes the model's dataset, so shared labels such as `Healthy` get the right crop. `Predictor.model_dataset` holds the registry dataset key.
- `smoke_test_loopmobile.py`: one load and predict per model, plus the registry, the label parsing and the CLI.

### v1.2.0 — PlantDoc dataset
- **New dataset `plantdoc`** (`models/plantdoc_registry.json`): 28 classes of in-the-field leaf photos across 13 crops. `Predictor(dataset="plantdoc")` loads the default model.
- **2 PyTorch models**, each a frozen ImageNet timm backbone with a trained MLP head:
  - `plantdoc_efficientformerv2_s2_v1` *(default until 1.3.0)*: EfficientFormerV2-S2, 12M params, test acc 57.5 %, macro-F1 57.1
  - `plantdoc_mobilenetv4_conv_m_v1`: MobileNetV4-Conv-Medium, 8M params, test acc 48.8 %, macro-F1 46.9
  - Scores are on PlantDoc's official test set (252 images) and were reproduced by the installed wheel.
- **`PyTorchBackend`** reads a new checkpoint format: `backbone.*` + `head.*` with `model_spec`, `hidden`, `classes` and its own eval preprocessing (resize, center crop, mean/std). Selected with `"preprocessing": "bundle"`. No labels file is needed.
- **Label parsing:** PlantDoc names (`Tomato_leaf`, `Corn_rust_leaf`, …) map to `crop` / `disease` / `is_healthy` through a lookup table. PlantVillage parsing is unchanged.
- `timm>=1.0.9` (was `>=0.9.0`), needed for MobileNetV4.
- `smoke_test_plantdoc.py`: 20 checks. Set `PLANTDOC_TEST_DIR` to also check accuracy on the official test set.

### v1.1.x — Rice dataset
- Multi-dataset support (`Predictor(dataset=...)`, `plantdoc datasets`, auto-merged `*_registry.json` files) and 7 PyTorch rice models (v1.1.0). v1.1.1 was a version bump plus doc updates.

### v1.0.3
- **ExplainablePredictor** — new class wrapping `Predictor` that produces **Grad-CAM heatmaps** showing which leaf regions drove a prediction:
  - `explain(img, save_to="cam.jpg")` returns the prediction dict (with parsed `crop`/`disease`/`is_healthy`) plus `layer_name` and `heatmap_path`
  - Auto-detects the last 4D conv feature-map layer; override with `layer_name`. Also supports `class_index`, `alpha`, and `return_heatmap` (raw `heatmap` + `overlay` arrays)
  - **Keras models only.** PyTorch (ViT/Swin) raises `NotImplementedError`; PyTorch Grad-CAM is deferred (see roadmap E). No new dependencies — jet colormap implemented in pure numpy
  - Existing `Predictor`/`BatchPredictor`/`GuardedPredictor` — zero changes
- **CLI additions** (existing commands unchanged):
  - `plantdoc explain leaf.jpg --save-to cam.jpg` — Grad-CAM from the terminal (`--model`, `--layer`, `--class-index`, `--alpha`, `--json`); prints a friendly message for unsupported PyTorch models
  - `plantdoc predict leaf.jpg --guard` — routes through `GuardedPredictor` (`--guard-threshold`, `--min-confidence`); works in single and batch mode
- **GuardedPredictor** — new class wrapping `Predictor` with a two-layer guard:
  - Layer 1: CLIP (`openai/clip-vit-base-patch32`) text-image similarity scores the image against leaf/non-leaf prompts; rejects anything below `guard_threshold` (default 0.5) as `{"label": "unknown", "is_leaf": False}`
  - Layer 2: optional `min_confidence` floor on the disease model's top-1 output
  - CLIP lazy-loads on first call (~400MB, cached by HuggingFace); `import GuardedPredictor` is instant
  - Result always includes `is_leaf`, `guard_score`, `crop`, `disease`, `is_healthy`
- **Label parsing** (`utils/label_parser.py`): auto-splits `Apple___Apple_scab` → `crop="Apple"`, `disease="Apple scab"`, `is_healthy=False`; `Blueberry___healthy` → `is_healthy=True`
- `transformers>=4.30.0` added to `install_requires`
- Existing `Predictor`, `BatchPredictor`, CLI — zero changes

### v1.0.2
- Fixed bare module imports (`from pytorch_backend` → `from .pytorch_backend`, `from predictor` → `from .predictor`) that caused `ModuleNotFoundError` when installed via pip
- `__init__.py` now correctly exports `Predictor`, `BatchPredictor`, and `list_available_models`
- Added `smoke_test.py` — pre-publish test that installs the wheel in a clean environment and verifies all public APIs
- Added **top-K predictions**: `predict(img_path, top_k=3)` returns ranked predictions; works on both Keras and PyTorch backends; `BatchPredictor.run()` also accepts `top_k`
- **PIL Image support**: `predict()` and `BatchPredictor.run()` now accept `PIL.Image` objects directly alongside file paths — enables Streamlit, FastAPI, and any in-memory pipeline without saving to disk first
- **CLI** (`plantdoc` command): `plantdoc models`, `plantdoc predict leaf.jpg`, `--top-k`, `--json`, batch folder mode, `--output .csv/.json`; registered via `console_scripts` entry point in `setup.py`; `click>=8.0.0` added as dependency

---

## Build Status at a Glance

> Priority order based on widest real-world impact.

| ID | Feature | Status | Notes |
|----|---------|--------|-------|
| A | Confidence threshold / "unknown" detection | ✅ Built | `GuardedPredictor` (`min_confidence` + CLIP leaf guard) |
| B | Label parsing (`crop`/`disease`/`is_healthy`) | ✅ Built | `utils/label_parser.py` |
| C | Top-K predictions | ✅ Built | v1.0.2 |
| D | Grad-CAM heatmaps | ✅ Built | `ExplainablePredictor` (Keras only) + `plantdoc explain` |
| H | CLI tool | ✅ Built | `plantdoc models/predict/explain`, `--guard` |
| E | PyTorch feature extraction + Grad-CAM (ViT/Swin) | ⏳ Pending | still `NotImplementedError`; PyTorch Grad-CAM deferred |
| F | Async batch processing | ⏳ Pending | `ThreadPoolExecutor` over `BatchPredictor.run()` |
| G | Model ensembling | ⏳ Pending | average softmax of CNN + ViT |
| I | Benchmark runner | ⏳ Pending | evaluate all models on a labeled folder |
| J | Confusion matrix + per-class F1 | ⏳ Pending | |
| K | FastAPI / Flask REST endpoint | ⏳ Pending | `plantdoc serve` |
| L | Streamlit demo app | ⏳ Pending | upload → predict + Grad-CAM |
| M | Mobile inference (TFLite / ONNX) | ⏳ Pending | MobileNetV2 export |
| N | Custom fine-tuning script | ⏳ Pending | `Trainer` |
| O | SMOTE / embedding augmentation | ⏳ Pending | uses `extract_features()` |
| P | Async progress callbacks | ⏳ Pending | hooks for batch jobs |

**Suggested next:** E (unblocks ViT/Swin users) or I+J (benchmark + confusion matrix — directly useful for paper tables).

---

### Priority 1 — ✅ Shipped (v1.0.3)

**A. ~~Confidence Threshold / "Unknown" Detection~~ ✓ Built** — shipped as `GuardedPredictor`: a CLIP leaf-guard rejects non-leaf images, and an optional `min_confidence` floor returns `"unknown"` for low-confidence disease predictions.
```python
from plantdoc_predictor import GuardedPredictor
gp = GuardedPredictor(model_name="densenet169_v1", min_confidence=0.6)
gp.predict("dog.jpg")
# → {"label": "unknown", "is_leaf": False, "guard_score": 0.13, ...}
```

**B. ~~Label Parsing (`crop` + `disease` fields)~~ ✓ Built** — `utils/label_parser.py` auto-parses every result.
```python
# {"label": "Apple___Apple_scab", "crop": "Apple", "disease": "Apple scab", "is_healthy": False, "confidence": 0.98}
```

---

### Priority 2

**C. ~~Top-K Predictions~~ ✓ Done (v1.0.2)**

**D. ~~Grad-CAM Heatmaps~~ ✓ Done (v1.0.3 — `ExplainablePredictor`, Keras only)**
Shipped as `ExplainablePredictor` + the `plantdoc explain` CLI command. Outputs a heatmap overlaid on the original leaf. **PyTorch (ViT/Swin) Grad-CAM is deferred** — would need forward/backward hooks: ConvNeXt-PyTorch is easy, Swin needs token→grid reshape, and ViT needs attention-based maps (Grad-CAM is the wrong tool there). Tracked with roadmap E.

---

### Priority 3

**E. Feature Extraction for PyTorch Backend** ← *research gap*
Currently raises `NotImplementedError` for ViT and Swin — the best-performing models in the registry. Researchers using embeddings, clustering, or SMOTE hit a wall immediately. Implement via forward hooks on named modules.

**F. Async Batch Processing** ← *production gap*
`BatchPredictor` is sequential. Anyone processing a field survey of 500+ images will notice. `ThreadPoolExecutor` wraps the existing `run()` in ~20 lines.

---

### Further Down the Road

**G. Model Ensembling**
Average softmax outputs from 2–3 complementary models (e.g., CNN + ViT). The existing `get_model()` API already exposes what's needed.

**H. ~~CLI Tool~~ ✓ Done (v1.0.2)**

**I. Benchmark Runner**
Given a labeled test folder, evaluate all 20 models and output a comparison table (accuracy, inference time, model size). Useful for paper baselines and model selection.

**J. Confusion Matrix Generator**
Per-model confusion matrix + per-class F1 scores. Critical for identifying which disease pairs are hard to distinguish.

**K. FastAPI / Flask REST Endpoint**
Wrap the predictor in an HTTP API. Input: image file upload. Output: JSON with label, confidence, top-K predictions. PIL support is already in place.

**L. Streamlit Demo App**
Upload a leaf image, pick a model, see the prediction + Grad-CAM heatmap. PIL input support is already in place — `Image.open(uploaded_file)` passes directly to `predict()`.

**M. Mobile-Optimized Inference**
Export MobileNetV2 to TFLite or ONNX for on-device inference — no internet required for farmers in low-connectivity areas.

**N. Custom Fine-Tuning Script**
A training wrapper that takes a user's image folder (organized by class), loads a registry model, and fine-tunes the final layers. Makes the library useful for new crops or custom datasets.

**O. SMOTE / Embedding-Based Augmentation**
Use `extract_features()` to get embeddings, then apply SMOTE in feature space to oversample rare disease classes.

**P. Async Progress Callbacks**
Hook system for batch jobs: `on_image_start`, `on_image_done`, `on_error` — useful for long-running jobs and UI progress bars.

---

## Architecture at a Glance

```
plantdoc_predictor/
├── predictor.py                        ← Main API (Predictor class)
├── batch_predictor.py                  ← Batch inference + CSV/JSON export
├── pytorch_backend.py                  ← PyTorch/timm inference backend
├── guarded_predictor.py                ← CLIP-gated guard mode (v1.0.3)
├── explainable_predictor.py            ← Grad-CAM heatmaps, Keras (v1.0.3)
├── recursive_additive_attention_v1.py  ← Custom attention layers (IEEE paper)
├── cli.py                              ← CLI via click (models/predict/explain, --guard)
├── utils/
│   ├── preprocessing.py                ← Per-model image preprocessing
│   ├── postprocessing.py               ← Output formatting
│   └── label_parser.py                 ← Parses 'Crop___Disease' labels (v1.0.3)
└── models/
    └── model_registry.json             ← 20 models, remote URLs, metadata
```

Models auto-download from Hugging Face on first use and are cached in `~/.plantdoc/`.
