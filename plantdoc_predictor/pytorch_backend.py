# -*- coding: utf-8 -*-
"""
Created on Thu Apr 16 14:50:33 2026

@author: Subham Divakar
"""

import os
import json
import torch
import numpy as np
from PIL import Image
import timm
import torch.nn as nn
from torchvision import transforms


# =========================================================================
# MLP-head checkpoint format (rice disease models)
#
# These checkpoints wrap a headless timm backbone (num_classes=0) with a
# custom MLP head. The reconstruction below MUST match the training script
# exactly, or load_state_dict will fail. The bundle is self-describing:
# it carries model_name, in_features, num_classes and class_to_idx, so no
# separate labels file is required.
# =========================================================================
def _build_mlp_head(in_features, num_classes):
    """Uniform MLP head — must match the rice training script exactly."""
    return nn.Sequential(
        nn.Linear(in_features, 1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, num_classes),
    )


class _ModelWithMLPHead(nn.Module):
    """Headless timm backbone + custom MLP head (rice checkpoint format)."""

    def __init__(self, backbone, mlp_head):
        super().__init__()
        self.backbone = backbone
        self.mlp_head = mlp_head

    def forward(self, x):
        return self.mlp_head(self.backbone(x))


class PyTorchBackend:
    def __init__(
    self,
    model_path,
    model_name,
    label_path=None,
    input_size=(224, 224),
    preprocessing_type="vit"):
        self.framework = "pytorch"
        self.model_name = model_name
        self.input_size = input_size
        self.preprocessing_type = preprocessing_type

        bundle = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False)
        
        # =========================================
        # CASE 0: MLP-head bundle (rice disease models)
        # Detected by `in_features` + `state_dict`, which the older
        # checkpoints below never carry. Checked first so that rice Swin
        # models don't get misrouted into _load_swin_model.
        # =========================================
        self._bundle_class_to_idx = None
        if (isinstance(bundle, dict)
                and "in_features" in bundle
                and "state_dict" in bundle):
            self.model = self._load_mlp_head_model(bundle)
            self._bundle_class_to_idx = bundle.get("class_to_idx")

        # =========================================
        # CASE 1: Bundle format (correct format)
        # =========================================
        elif isinstance(bundle, dict) and "model_name" in bundle:

            model_name = bundle["model_name"]

            if "swin" in model_name.lower():
                self.model = self._load_swin_model(bundle)
            elif "regnet" in model_name.lower():
                self.model = self._load_regnet_model(bundle)
            else:
                self.model = timm.create_model(
                    bundle["model_name"],
                    pretrained=False
                )

                in_features = self.model.head.in_features

                self.model.head = nn.Sequential(
                    nn.Linear(in_features, 512),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, bundle["num_classes"])
                )

                self.model.load_state_dict(bundle["model_state_dict"])
        
        # =========================================
        # CASE 2: Full model (DataParallel or raw)
        # =========================================
        else:
            print("⚠ Detected full model file")
        
            if isinstance(bundle, torch.nn.DataParallel):
                self.model = bundle.module
            else:
                self.model = bundle
        
        # Final step
        self.model.eval()
    
        #self.model = timm.create_model(
         #   bundle["model_name"],
          #  pretrained=False
        #)

        #in_features = self.model.head.in_features
        
        #self.model.head = nn.Sequential(
         #   nn.Linear(in_features, 512),
          #  nn.GELU(),
           # nn.Dropout(0.3),
            #nn.Linear(512, bundle["num_classes"])
        #)
        
        #self.model.load_state_dict(bundle["model_state_dict"])
        #self.model.eval()

        self.labels = []

        if label_path and os.path.exists(label_path):
            with open(label_path, "r") as f:
                data = json.load(f)

            if isinstance(data, dict) and "labels" in data:
                self.labels = data["labels"]

            elif isinstance(data, dict):
                idx_to_class = {v: k for k, v in data.items()}
                self.labels = [idx_to_class[i] for i in range(len(idx_to_class))]

        # No labels file: derive them from the checkpoint's class_to_idx
        # (self-describing rice bundles). Index order matches training.
        elif self._bundle_class_to_idx:
            idx_to_class = {v: k for k, v in self._bundle_class_to_idx.items()}
            self.labels = [idx_to_class[i] for i in range(len(idx_to_class))]

    def _load_mlp_head_model(self, bundle):
        """Rebuild a headless timm backbone + custom MLP head, then load weights."""
        backbone = timm.create_model(
            bundle["model_name"], pretrained=False, num_classes=0
        )
        mlp_head = _build_mlp_head(bundle["in_features"], bundle["num_classes"])
        model = _ModelWithMLPHead(backbone, mlp_head)
        model.load_state_dict(bundle["state_dict"])
        return model

    def _load_swin_model(self, bundle):
        model = timm.create_model(
            bundle["model_name"],
            pretrained=False,
            num_classes=bundle["num_classes"]
        )
        model.load_state_dict(bundle["model_state_dict"])
        return model

    def _load_regnet_model(self, bundle):
        state_dict = bundle["model_state_dict"]
        num_classes = bundle["num_classes"]
        model_name_str = bundle["model_name"]

        model = timm.create_model(model_name_str, pretrained=False, num_classes=num_classes)

        # Try direct load first (works when timm version matches training env)
        try:
            model.load_state_dict(state_dict)
            return model
        except RuntimeError:
            pass

        # Timm version mismatch: checkpoint saved head as head.fc (old ClassifierHead)
        # but current timm creates NormMlpClassifierHead with indexed layers (head.0, head.3).
        # Remap by matching tensor shapes so it works across timm versions.
        if "head.fc.weight" in state_dict:
            fc_weight = state_dict["head.fc.weight"]
            fc_bias   = state_dict["head.fc.bias"]
            current   = model.state_dict()

            head_w_key = next(
                (k for k in current if "head" in k and k.endswith(".weight")
                 and current[k].shape == fc_weight.shape),
                None
            )
            head_b_key = next(
                (k for k in current if "head" in k and k.endswith(".bias")
                 and current[k].shape == fc_bias.shape),
                None
            )

            remapped = {k: v for k, v in state_dict.items()
                        if not k.startswith("head.fc")}
            if head_w_key:
                remapped[head_w_key] = fc_weight
            if head_b_key:
                remapped[head_b_key] = fc_bias

            model.load_state_dict(remapped, strict=False)
            return model

        raise RuntimeError(
            f"Cannot load RegNet checkpoint '{model_name_str}': unrecognised head structure. "
            f"Keys found: {[k for k in state_dict if 'head' in k]}"
        )

    def predict(self, img_path, top_k=1):
        x = self.preprocess(img_path)

        with torch.no_grad():
            preds = self.model(x)
            probs = torch.softmax(preds, dim=1)

        top_k = min(top_k, probs.shape[1])
        top_probs, top_indices = torch.topk(probs[0], k=top_k)

        top_results = [
            {
                "label": self.labels[idx.item()] if self.labels else f"Class_{idx.item()}",
                "confidence": prob.item()
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        result = {
            "model": self.model_name,
            "label": top_results[0]["label"],
            "confidence": top_results[0]["confidence"],
        }
        if top_k > 1:
            result["top_k"] = top_results

        return result

    def get_model(self):
        return self.model

    def get_weights(self):
        return self.model.state_dict()

    def get_weights_info(self):
        return {
            name: tuple(param.shape)
            for name, param in self.model.state_dict().items()
        }

    def list_layers(self):
        return [name for name, _ in self.model.named_modules()]

    def summary(self):
        print(f"\nModel: {self.model_name}")
        print(f"Framework: PyTorch")
        print(f"Input size: {self.input_size}")
        print(self.model)

    def extract_features(self, img_path, layer_name=None):
        raise NotImplementedError(
            "Feature extraction for PyTorch backend not implemented yet."
        )
        
    def preprocess(self, img_input):
        """
        Preprocess image for PyTorch model inference.

        Parameters
        ----------
        img_input : str or PIL.Image.Image
            File path or an already-loaded PIL image.
        """
        if isinstance(img_input, Image.Image):
            img = img_input.convert("RGB")
        else:
            if not os.path.exists(img_input):
                raise FileNotFoundError(f"Image not found: {img_input}")
            img = Image.open(img_input).convert("RGB")
    
        # -----------------------------------
        # ViT / Swin — just resize to model input
        # -----------------------------------
        if self.preprocessing_type in ("vit", "swin"):
            transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        # -----------------------------------
        # RegNet / Rice — standard ImageNet eval protocol
        # (resize short edge to 256, center-crop to model input size).
        # Matches the rice training/eval transform exactly.
        # -----------------------------------
        elif self.preprocessing_type in ("regnet", "rice"):
            short_edge = int(self.input_size[0] * 256 / 224)
            transform = transforms.Compose([
                transforms.Resize(short_edge),
                transforms.CenterCrop(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
        # -----------------------------------
        # Simple Rescale Only
        # -----------------------------------
        elif self.preprocessing_type == "rescale":
            transform = transforms.Compose([
                transforms.Resize(self.input_size),
                transforms.ToTensor()
            ])
    
        # -----------------------------------
        # Add Future Custom Pipelines Here
        # -----------------------------------
        else:
            raise ValueError(
                f"Unsupported PyTorch preprocessing type: {self.preprocessing_type}"
            )
    
        return transform(img).unsqueeze(0)