"""
PlantDoc Predictor
------------------
A unified API for predicting plant diseases from leaf images
using pre-trained or custom deep learning models.

Author: Subham Divakar
Version: 1.0.0
"""

import os
import glob
import json
import numpy as np
import requests
from tqdm import tqdm
from PIL import Image as PILImage
from tensorflow.keras.models import Model
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess
try:
    from .pytorch_backend import PyTorchBackend
except ImportError:
    from pytorch_backend import PyTorchBackend

# ---------------------------------------------------------------------
# Default dataset — used when the caller specifies neither a model nor a
# dataset. Keeps the historical PlantVillage-first behaviour.
# ---------------------------------------------------------------------
DEFAULT_DATASET = "plantvillage"


# ---------------------------------------------------------------------
# Helper: Load Model Registry
#
# Every `*_registry.json` file under models/ is a self-contained dataset
# bundle ({"datasets": {...}, "models": [...]}). They are auto-discovered
# and merged, so adding a new dataset is a pure data change — drop in a
# new <dataset>_registry.json, no code edits required.
# ---------------------------------------------------------------------
def _load_all_registries():
    """Discover and merge every *_registry.json under models/.

    Returns
    -------
    (models, datasets) : (list, dict)
    """
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    paths = sorted(glob.glob(os.path.join(models_dir, "*_registry.json")))
    if not paths:
        raise FileNotFoundError("No *_registry.json files found in models/ directory.")

    models = []
    datasets = {}
    seen_models = set()

    for path in paths:
        with open(path, "r") as f:
            data = json.load(f)

        for name, info in data.get("datasets", {}).items():
            if name in datasets:
                print(f"⚠ Duplicate dataset key '{name}' in {os.path.basename(path)} — keeping first definition.")
                continue
            datasets[name] = info

        for m in data.get("models", []):
            if m["name"] in seen_models:
                print(f"⚠ Duplicate model name '{m['name']}' in {os.path.basename(path)} — skipping.")
                continue
            seen_models.add(m["name"])
            models.append(m)

    return models, datasets


def load_model_registry():
    """Return the merged list of all models across every registry file."""
    models, _ = _load_all_registries()
    return models


def load_datasets():
    """Return the merged {dataset_key: dataset_info} mapping."""
    _, datasets = _load_all_registries()
    return datasets


def _resolve_default_model(dataset_key):
    """Return the configured default model name for a dataset key."""
    datasets = load_datasets()
    info = datasets.get(dataset_key)
    if info is None:
        available = ", ".join(sorted(datasets)) or "none"
        raise ValueError(
            f"Unknown dataset '{dataset_key}'. Available datasets: {available}."
        )
    default_model = info.get("default_model")
    if not default_model:
        raise ValueError(f"Dataset '{dataset_key}' has no default_model configured.")
    return default_model

# ---------------------------------------------------------------------
# Model Cache Directory
# ---------------------------------------------------------------------
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".plantdoc")
os.makedirs(CACHE_DIR, exist_ok=True)


def download_if_needed(url, filename, verbose=True):
    """Download file from URL into local cache if not already present."""
    save_path = os.path.join(CACHE_DIR, filename)

    if os.path.exists(save_path):
        if verbose:
            print(f"✔ Using cached file: {filename}")
        return save_path

    if verbose:
        print(f"⬇ Downloading {filename}...")

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 8192

    with open(save_path, "wb") as f, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        desc=filename,
        disable=not verbose
    ) as bar:
        for chunk in response.iter_content(block_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))

    return save_path



# ---------------------------------------------------------------------
# Predictor Class
# ---------------------------------------------------------------------
class Predictor:
    """
    PlantDoc Predictor — Predicts plant leaf diseases using built-in or custom models.
    
    Example:
    --------
    >>> from plantdoc_predictor import Predictor
    >>> predictor = Predictor(model_name="inceptionv3")
    >>> result = predictor.predict("leaf.jpg")
    >>> print(result)
    {'model': 'inceptionv3', 'label': 'Tomato___Late_blight', 'confidence': 0.984}
    """

    def __init__(self, model_name=None, model_path=None, label_path=None,
                 dataset=None, verbose=False):
        """
        Initialize the Predictor.

        Parameters
        ----------
        model_name : str, optional
            Name of a built-in model (must exist in a registry file).
            When given, it always takes precedence over `dataset`.
        model_path : str, optional
            Path to a custom-trained model (.h5 file).
        label_path : str, optional
            Path to custom labels JSON (overrides default labels).
        dataset : str, optional
            Dataset key (e.g. "plantvillage", "rice"). When no model_name is
            given, the dataset's configured default model is loaded. If
            neither model_name nor dataset is given, the default dataset
            ('plantvillage') is used.
        """
        self.registry = load_model_registry()
        self.verbose = verbose

        # Resolve model_name from the dataset when the caller didn't name one.
        # Explicit model_name always wins; dataset only selects a default.
        if not model_path and not model_name:
            self.dataset = dataset or DEFAULT_DATASET
            model_name = _resolve_default_model(self.dataset)
        else:
            self.dataset = dataset

        # Case 1 — custom model provided
        if model_path:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Custom model not found: {model_path}")
            self.model = load_model(model_path)
            self.model_name = os.path.basename(model_path)
            self.labels = []
            self.input_size = (224, 224)

            # Load custom label file (if provided)
            if label_path and os.path.exists(label_path):
                with open(label_path, "r") as f:
                    self.labels = json.load(f).get("labels", [])

        # Case 2 — load built-in model
        elif model_name:
            model_info = next((m for m in self.registry if m["name"] == model_name), None)
            if not model_info:
                raise ValueError(f"Model '{model_name}' not found in registry.")
            
            model_url = model_info["remote_model"]
            labels_url = model_info.get("remote_labels")

            file_type = model_info.get("file_type", "h5")

            model_filename = f"{model_name}.{file_type}"
            model_path = download_if_needed(model_url, model_filename, self.verbose)

            # Labels are optional: some checkpoints (e.g. rice models) embed
            # their own class_to_idx, so no separate labels file is downloaded.
            if labels_url:
                labels_filename = f"{model_name}_labels.json"
                label_path = download_if_needed(labels_url, labels_filename, self.verbose)
            else:
                label_path = None
            
            # -----------------------------
            # Framework Split
            # -----------------------------
            framework = model_info.get("framework", "keras").lower()
            self.framework = framework

            # Common attributes set for every framework so callers (and the
            # Guarded/Batch wrappers) can always read predictor.model_name.
            self.model_name = model_name
            self.input_size = tuple(model_info.get("input_size", [224, 224]))
            self.accuracy = model_info.get("accuracy", None)
            self.description = model_info.get("description", "")
            self.model_dataset = model_info.get("dataset")   # registry dataset key (label parsing)

            if framework == "keras":
                print('keras framework detected')
                # ---------------------------------------------------------
                # Handle models with custom layers
                # ---------------------------------------------------------
                
                if model_name == "rec_add_attention_v1":
                    from .recursive_additive_attention_v1 import RecursiveAdditiveAttentionModule, AdditiveAttention
                    self.model = load_model(
                        model_path,
                        custom_objects={
                            "AdditiveAttention": AdditiveAttention,
                            "RecursiveAdditiveAttentionModule": RecursiveAdditiveAttentionModule
                            },
                        compile=False
                        )
                else:
                    self.model = load_model(model_path)
                    
                    
                self.model_name = model_name
                self.input_size = tuple(model_info.get("input_size", [224, 224]))
                self.accuracy = model_info.get("accuracy", None)
                self.description = model_info.get("description", "")
                self.preprocessing_type = model_info.get("preprocessing", "rescale")

                self.labels = []
                if label_path:
                    with open(label_path, "r") as f:
                        data = json.load(f)

                    # Case 1: {"labels": [...]}
                    if isinstance(data, dict) and "labels" in data:
                        self.labels = data["labels"]

                    # Case 2: {"class_name": index}
                    elif isinstance(data, dict):
                        # 🔥 Reverse mapping
                        idx_to_class = {v: k for k, v in data.items()}
                        # Convert to list (index aligned)
                        self.labels = [idx_to_class[i] for i in range(len(idx_to_class))]

                    else:
                        raise ValueError("Unsupported label format in JSON.")
        
            elif framework == "pytorch":
                print('pytorch framework detected')
                self.backend = PyTorchBackend(
                    model_path=model_path,
                    model_name=model_name,
                    label_path=label_path,
                    input_size=tuple(model_info.get("input_size", [224, 224])),
                    preprocessing_type=model_info.get("preprocessing", "vitbase16")
                )
        
            else:
                raise ValueError(f"Unsupported framework '{framework}' for model '{model_name}'")

        else:
            raise ValueError("Please provide either model_name or model_path.")

    def get_model(self, model_name=None):
        """
        Return the full model.
    
        Parameters
        ----------
        model_name : str, optional
            If provided, validates the requested model name.
    
        Returns
        -------
        keras.Model
        """
    
        # If user passes model_name, validate it
        if model_name:
            if model_name != self.model_name:
                raise ValueError(
                    f"Loaded model is '{self.model_name}', not '{model_name}'. "
                    "Initialize Predictor with the desired model_name."
                )
    
        return self.model
    
    def get_weights(self, model_name=None):
        """
        Return model weights.
    
        Parameters
        ----------
        model_name : str, optional
            If provided, validates the requested model name.
    
        Returns
        -------
        list
            List of numpy arrays representing model weights
        """
    
        if model_name:
            if model_name != self.model_name:
                raise ValueError(
                    f"Loaded model is '{self.model_name}', not '{model_name}'. "
                    "Initialize Predictor with the desired model_name."
                )
    
        return self.model.get_weights()

    def get_weights_info(self):
        """
        Return layer-wise weight shapes.
    
        Returns
        -------
        dict
            {layer_name: [weight_shapes]}
        """
    
        info = {}
    
        for layer in self.model.layers:
            weights = layer.get_weights()
            if weights:
                info[layer.name] = [w.shape for w in weights]
    
        return info

    def extract_features(self, img_path, layer_name=None):
        """
        Extract features from a specific layer.
    
        Parameters
        ----------
        img_path : str
            Path to input image
        layer_name : str, optional
            Name of the layer to extract features from.
            If None, uses second last layer.
    
        Returns
        -------
        numpy.ndarray
            Extracted feature vector
        """
    
        # Preprocess image
        x = self.preprocess(img_path)
    
        # Default: use second last layer (common for embeddings)
        if layer_name is None:
            layer = self.model.layers[-2]
        else:
            try:
                layer = self.model.get_layer(layer_name)
            except:
                raise ValueError(f"Layer '{layer_name}' not found in model")
    
        # Create feature extractor model
        feature_model = Model(
            inputs=self.model.input,
            outputs=layer.output
        )
    
        # Extract features
        features = feature_model.predict(x)
    
        return features    
    
    def list_layers(self):
        """
        Return list of all layer names in the model.
        """
        return [layer.name for layer in self.model.layers]

    # -----------------------------------------------------------------
    # Image Preprocessing
    # -----------------------------------------------------------------
    def preprocess(self, img_input):
        """
        Load and preprocess an image for model inference.

        Parameters
        ----------
        img_input : str or PIL.Image.Image
            File path or an already-loaded PIL image.
        """
        if isinstance(img_input, PILImage.Image):
            img = img_input.convert("RGB").resize(self.input_size)
            x = image.img_to_array(img)
        else:
            if not os.path.exists(img_input):
                raise FileNotFoundError(f"Image not found: {img_input}")
            img = image.load_img(img_input, target_size=self.input_size)
            x = image.img_to_array(img)

        x = np.expand_dims(x, axis=0)

        if self.preprocessing_type == "efficientnet":
            x = eff_preprocess(x)
        elif self.preprocessing_type == "convnext":
            x = convnext_preprocess(x)
        else:
            x = x / 255.0
        return x

    # -----------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------
    def predict(self, img_path, top_k=1):
        """
        Predict the disease label from a given leaf image.

        Parameters
        ----------
        img_path : str
            Path to the input image.
        top_k : int, optional
            Number of top predictions to return (default 1).
            When top_k > 1, result includes a 'top_k' list of
            {label, confidence} dicts sorted by confidence descending.

        Returns
        -------
        dict
            Always contains 'model', 'label', 'confidence' (top-1).
            When top_k > 1 also contains 'top_k' list.
        """
        if self.framework == "pytorch":
            return self.backend.predict(img_path, top_k=top_k)

        x = self.preprocess(img_path)
        preds = self.model.predict(x)

        top_k = min(top_k, len(self.labels) if self.labels else preds.shape[1])
        top_indices = np.argsort(preds[0])[::-1][:top_k]

        top_results = [
            {
                "label": self.labels[i] if self.labels else f"Class_{i}",
                "confidence": float(preds[0][i])
            }
            for i in top_indices
        ]

        if self.verbose:
            print("\n================= Prediction Result =================")
            print(f"📂 Image Path     : {img_path}")
            print(f"🧩 Model Used     : {self.model_name}")
            print(f"✅ Predicted Class: {top_results[0]['label']}")
            print(f"🔢 Confidence     : {top_results[0]['confidence'] * 100:.2f}%")
            if top_k > 1:
                print(f"\n🏆 Top-{top_k} Predictions:")
                for rank, r in enumerate(top_results, 1):
                    print(f"   {rank}. {r['label']:45} → {r['confidence'] * 100:.2f}%")
            print("=====================================================\n")

        result = {
            "model": self.model_name,
            "label": top_results[0]["label"],
            "confidence": top_results[0]["confidence"],
        }
        if top_k > 1:
            result["top_k"] = top_results

        return result

    # -----------------------------------------------------------------
    # Info and Utility Methods
    # -----------------------------------------------------------------
    def get_labels(self):
        """Return the list of class labels for the current model."""
        return self.labels

    def summary(self):
        """Print the summary of the loaded model."""
        print(f"\nModel: {self.model_name}")
        print(f"Input size: {self.input_size}")
        if hasattr(self, "accuracy"):
            print(f"Reported accuracy: {self.accuracy * 100:.2f}%")
        if hasattr(self, "description"):
            print(f"Description: {self.description}\n")
        self.model.summary()


# ---------------------------------------------------------------------
# Utility: List Available Models
# ---------------------------------------------------------------------
def list_available_models(dataset=None):
    """Lists available models, optionally filtered to a single dataset.

    Parameters
    ----------
    dataset : str, optional
        Dataset key (e.g. "rice"). When given, only models for that dataset
        are listed. Matching is case-insensitive.
    """
    models = load_model_registry()
    if dataset:
        models = [m for m in models if m.get("dataset", "").lower() == dataset.lower()]

    header = "Available Models" + (f" — dataset '{dataset}'" if dataset else "")
    print(f"\n{header}:\n" + "-" * len(header))
    for m in models:
        acc = f"{m.get('accuracy', 0) * 100:.2f}%" if "accuracy" in m else "N/A"
        print(f"- {m['name']:22} | {m.get('dataset', '?'):12} | Input: {m['input_size']} | Acc: {acc} | {m.get('description', '')}")
    print()
    return [m["name"] for m in models]


def list_datasets():
    """List every supported dataset and its default model.

    Returns
    -------
    list of str
        The dataset keys.
    """
    datasets = load_datasets()
    models = load_model_registry()

    print("\nSupported Datasets:\n-------------------")
    for key, info in datasets.items():
        n_models = sum(1 for m in models if m.get("dataset") == key)
        print(
            f"- {key:14} | {info.get('display_name', key):22} | "
            f"{info.get('num_classes', '?')} classes | "
            f"{n_models} models | default: {info.get('default_model', '?')}"
        )
    print()
    return list(datasets.keys())
