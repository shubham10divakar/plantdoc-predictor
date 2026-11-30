"""imha.py: IMHA (Interacting Multi-Head Attention) network, CVIP 2026.

"IMHA: Entropy-Guided Iterative Multi-Head Interaction for Fine-Grained Plant
Disease Detection" (Divakar & Priyadarshini). Copied unchanged from the PyTorch
research repo (imha/models/backbone.py + imha/models/imha.py, merged into one
file). Pure PyTorch, no timm. Input: (B,3,224,224) RGB in [0, 1], no mean/std.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# =========================================================================
# Backbone (imha/models/backbone.py)
# =========================================================================
BACKBONE_CHANNELS = 64 + 128 + 256  # channels of the fused multi-scale map


def keras_bn(c: int) -> nn.BatchNorm2d:
    # Keras BatchNormalization(momentum=0.99, epsilon=1e-3) == torch momentum 0.01
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


def init_keras_(module: nn.Module) -> None:
    """Glorot-uniform weights and zero biases for every Conv/Linear (Keras defaults)."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class SEBlock(nn.Module):
    def __init__(self, filters: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(filters, max(filters // reduction, 1))
        self.fc2 = nn.Linear(max(filters // reduction, 1), filters)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, filters: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, filters, 3, stride=stride, padding=dilation, dilation=dilation)
        self.bn1 = keras_bn(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=dilation, dilation=dilation)
        self.bn2 = keras_bn(filters)
        self.se = SEBlock(filters)
        self.skip = nn.Conv2d(in_ch, filters, 1, stride=stride) if (in_ch != filters or stride != 1) else None

    def forward(self, x):
        identity = x if self.skip is None else self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + identity)


class OptimizedBackbone(nn.Module):
    out_channels = BACKBONE_CHANNELS

    def __init__(self):
        super().__init__()
        self.stage1 = ResidualBlock(3, 32, stride=2)
        self.stage2 = ResidualBlock(32, 64, stride=2)
        self.stage3 = ResidualBlock(64, 128, stride=2)
        self.stage4 = ResidualBlock(128, 256, stride=1, dilation=2)

    def forward(self, x):
        f2 = self.stage2(self.stage1(x))
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        size = f4.shape[-2:]
        # tf.image.resize(bilinear) == interpolate(bilinear, align_corners=False, antialias=False)
        f2_up = F.interpolate(f2, size=size, mode="bilinear", align_corners=False)
        f3_up = F.interpolate(f3, size=size, mode="bilinear", align_corners=False)
        return torch.cat([f2_up, f3_up, f4], dim=1)


# =========================================================================
# IMHA head (imha/models/imha.py)
# =========================================================================
VARIANTS = ("baseline", "mha", "entropy", "iterative", "full")
EPS = 1e-8


# --------------------------------------------------------------------------- #
# Functional pieces (free functions so they are unit-testable)
# --------------------------------------------------------------------------- #
def compute_multihead_entropy(probs_heads: torch.Tensor) -> torch.Tensor:
    """(B, K, N, C) probabilities -> (B, K, N) Shannon entropy (Eq. 4)."""
    return -(probs_heads * torch.log(probs_heads + EPS)).sum(-1)


def entropy_attention(entropy: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax over tokens of negative entropy (Eq. 5). (B, K, N) -> (B, K, N)."""
    return torch.softmax(-entropy / temperature, dim=-1)


def multihead_aggregate(h: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    """z = 1/K sum_k sum_n a_k(n) h(n) (Eqs. 6-7). h: (B,N,D), attention: (B,K,N) -> (B,D)."""
    return torch.einsum("bkn,bnd->bkd", attention, h).mean(1)


def diversity_loss(attention: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Orthogonality penalty ||A A^T - I||^2 on L2-normalised head maps (Eq. 13).

    reduction="mean" reproduces the notebook (mean over B, K, K entries);
    reduction="frobenius" is the literal paper form (sum over K x K, mean over batch).
    """
    a = F.normalize(attention, dim=-1, eps=1e-12)
    sim = a @ a.transpose(1, 2)  # (B, K, K)
    eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
    sq = (sim - eye).pow(2)
    if reduction == "frobenius":
        return sq.sum((1, 2)).mean()
    return sq.mean()


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
class MultiHeadLocalPrediction(nn.Module):
    """K independent token-level linear classifiers -> (B, K, N, C) probabilities (Eq. 3)."""

    def __init__(self, dim: int, num_classes: int, num_heads: int):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(dim, num_classes) for _ in range(num_heads))

    def forward(self, h):
        h = h.float()  # entropy / softmax are kept in fp32 under autocast
        with torch.autocast(device_type=h.device.type, enabled=False):
            return torch.stack([torch.softmax(head(h), dim=-1) for head in self.heads], dim=1)


class LearnedTokenAttention(nn.Module):
    """Ablation 'standard multi-head aggregation': a_k = softmax_N(w_k^T h)."""

    def __init__(self, dim: int, num_heads: int, temperature: float = 1.0):
        super().__init__()
        self.score = nn.Linear(dim, num_heads)
        self.temperature = temperature

    def forward(self, h):
        h = h.float()
        with torch.autocast(device_type=h.device.type, enabled=False):
            return torch.softmax(self.score(h).transpose(1, 2) / self.temperature, dim=-1)


class InteractionBlock(nn.Module):
    """Gated global-local refinement h + sigmoid(W_g[h;z]) * relu(W_f[h;z]) (Eqs. 8-11)."""

    def __init__(self, dim: int):
        super().__init__()
        self.z_proj = nn.Linear(dim, dim)
        self.gate = nn.Linear(2 * dim, dim)
        self.transform = nn.Linear(2 * dim, dim)

    def forward(self, h, z):
        z = self.z_proj(z).to(h.dtype)
        z = z[:, None, :].expand(-1, h.shape[1], -1)  # broadcast (Eq. 8)
        hz = torch.cat([h, z], dim=-1)
        return h + torch.sigmoid(self.gate(hz)) * F.relu(self.transform(hz))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class IMHANet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        variant: str = "full",
        num_heads: int = 4,
        num_iterations: int = 3,
        feature_dim: int = 256,
        temperature: float = 1.0,
        beta: float = 0.1,
        lambda_div: float = 0.05,
        entropy_reduction: str = "sum",
        diversity_reduction: str = "mean",
        diversity_on: str = "last",
        dropout: float = 0.0,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.num_classes = num_classes
        self.temperature = float(temperature)
        self.T = 1 if variant in ("mha", "entropy") else int(num_iterations)
        self.beta, self.lambda_div = float(beta), float(lambda_div)
        self.use_entropy_loss = variant in ("entropy", "iterative", "full") and beta > 0
        self.use_diversity = variant == "full" and lambda_div > 0
        self.entropy_reduction, self.diversity_reduction = entropy_reduction, diversity_reduction
        self.diversity_on = diversity_on

        self.backbone = OptimizedBackbone()
        c = self.backbone.out_channels
        if variant == "baseline":
            head_dim = c
        else:
            head_dim = feature_dim
            self.feature_proj = nn.Linear(c, feature_dim)
            if variant == "mha":
                self.token_attn = LearnedTokenAttention(feature_dim, num_heads, temperature)
            else:
                self.local_head = MultiHeadLocalPrediction(feature_dim, num_classes, num_heads)
            # The interaction output of the last iteration never reaches the classifier
            # (y_hat = W_c z^(T) is computed before it), so it is only built when T > 1.
            if self.T > 1:
                self.interaction = InteractionBlock(feature_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(head_dim, num_classes)
        init_keras_(self)

    def forward(self, x):
        """x: (B,3,H,W) in [0,1]. Returns dict(logits, aux_loss, ent_loss, div_loss,
        attentions[T x (B,K,N)], entropies[T x (B,K,N)], grid=(H',W'), features)."""
        feat = self.backbone(x)
        out = {"attentions": [], "entropies": [], "grid": tuple(feat.shape[-2:])}

        if self.variant == "baseline":
            z = feat.mean(dim=(2, 3))
        else:
            h = feat.flatten(2).transpose(1, 2)  # (B, N, C), row-major tokens
            h = self.feature_proj(F.normalize(h, dim=-1, eps=1e-12))
            for t in range(self.T):
                if self.variant == "mha":
                    attention = self.token_attn(h)
                else:
                    entropy = compute_multihead_entropy(self.local_head(h))
                    attention = entropy_attention(entropy, self.temperature)
                    out["entropies"].append(entropy)
                out["attentions"].append(attention)
                z = multihead_aggregate(h.float(), attention)
                if t < self.T - 1:
                    h = self.interaction(h, z)

        out["features"] = z
        out["logits"] = self.classifier(self.dropout(z)).float()

        aux = out["logits"].new_zeros(())
        if self.use_entropy_loss:
            terms = [(a * e).mean() for a, e in zip(out["attentions"], out["entropies"])]
            ent = torch.stack(terms).sum()
            if self.entropy_reduction == "mean":  # paper Eq. 14 normalisation (1/T)
                ent = ent / len(terms)
            out["ent_loss"] = ent
            aux = aux + self.beta * ent
        if self.use_diversity:
            maps = out["attentions"] if self.diversity_on == "all" else out["attentions"][-1:]
            div = torch.stack([diversity_loss(a, self.diversity_reduction) for a in maps]).mean()
            out["div_loss"] = div
            aux = aux + self.lambda_div * div
        out["aux_loss"] = aux
        return out
