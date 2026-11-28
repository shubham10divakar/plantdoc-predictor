"""loop_mobile.py: LoopMobileNetV4-M and LoopEfficientFormerV2-S2.

WholeLoop + parameter-free entropy exit (as LoopSwin-T, docs 13c / 14a / 14b), on top of the timm models:
    s        = Stem(img)                                     # stem + stage 1, run ONCE (56x56)
    z_1      = s
    h_k      = Stages2-4(z_k ; BN set k)                     # same weights every pass, 7x7
    z_{k+1}  = s + alpha * Up(BN_fb(W_fb h_k))               # top-down feedback, alpha zero-init
    logits_k = Head(h_k ; BN set k)                          # shared head: a prediction after every pass
    exit     : H_k = entropy(softmax(logits_k)) / log C ; stop at the first k >= K_min with H_k < tau

PyTorch + timm (pretrained ImageNet weights load directly). Export for phones: see export_modules().

    from loop_mobile import build_loop
    m = build_loop("mnv4_m", num_classes=38, K=3, pretrained=True)
    logits_list = m(x, return_all=True)              # training: all K passes (deep supervision)
    logits, k_exit = m(x, tau=0.2)                   # inference: per-image entropy exit
"""
import copy
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = {
    "mnv4_m": "mobilenetv4_conv_medium",
    "effv2_s2": "efficientformerv2_s2",
}


# --------------------------------------------------------------------------- per-pass BatchNorm
class PassState:
    """Shared, non-module state: which pass is running, and (export mode) the one-hot pass tensor."""

    def __init__(self):
        self.k = 0
        self.onehot = None


class PassBN(nn.Module):
    """K copies of one BatchNorm (incl. timm BatchNormAct2d); pass k uses copy min(k, K-1).

    Pretrained statistics and affine are copied into every set, so at init all passes see the same BN.
    Export mode (state.onehot set, eval only): y = act(x * (onehot @ scale) + onehot @ shift), one graph for all passes.
    """

    def __init__(self, bn, n_sets, state):
        super().__init__()
        self.bns = nn.ModuleList([copy.deepcopy(bn) for _ in range(n_sets)])
        self.state = [state]  # list: keeps it out of the module tree
        self.act = getattr(bn, "act", None)

    def tables(self):
        sc, sh = [], []
        for bn in self.bns:
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            sc.append(s)
            sh.append(bn.bias - bn.running_mean * s)
        return torch.stack(sc), torch.stack(sh)  # [K, C]

    def forward(self, x):
        st = self.state[0]
        if st.onehot is not None:
            sc, sh = self.tables()
            y = x * (st.onehot @ sc)[:, :, None, None] + (st.onehot @ sh)[:, :, None, None]
            return self.act(y) if self.act is not None else y
        return self.bns[min(st.k, len(self.bns) - 1)](x)


def make_bn_per_pass(module, n_sets, state):
    targets = [(n, m) for n, m in module.named_modules() if isinstance(m, nn.BatchNorm2d)]
    for name, bn in targets:
        parent = module
        *path, leaf = name.split(".")
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, leaf, PassBN(bn, n_sets, state))
    return len(targets)


# --------------------------------------------------------------------------- the model
class LoopMobile(nn.Module):
    def __init__(self, arch="mnv4_m", num_classes=1000, K=3, n_bn_sets=None, pretrained=False, span="s2-4",
                 up="nearest", untied=False, base=None):
        """span: "s2-4" (default: stem + stage 1 once, stages 2-4 looped), "s1-4" (whole loop, ablation O1) or
              "s3-4" (stem + stages 1-2 once, only stages 3-4 looped, ablation O2: cheaper extra passes).
        n_bn_sets: BN sets allocated (default K); passes beyond the last set reuse it.
        untied: control. K independent copies of stages 2-4 (+ head norms), same feedback; no PassBN needed.
        base: wrap an existing timm model (e.g. a fine-tuned base); it is deep-copied, not modified."""
        super().__init__()
        self.arch, self.K, self.up, self.untied = arch, K, up, untied
        if base is None:
            base = timm.create_model(ARCHS[arch], pretrained=pretrained, num_classes=num_classes)
        else:
            base = copy.deepcopy(base)
            num_classes = base.num_classes
        self.state = PassState()
        n_sets = n_bn_sets or K
        if arch == "mnv4_m":
            if span == "s2-4":
                stem = nn.Sequential(base.conv_stem, base.bn1, base.blocks[0])
                body = nn.Sequential(*base.blocks[1:4])
            elif span == "s3-4":
                stem = nn.Sequential(base.conv_stem, base.bn1, base.blocks[0], base.blocks[1])
                body = nn.Sequential(*base.blocks[2:4])
            else:
                stem = nn.Sequential(base.conv_stem, base.bn1)
                body = nn.Sequential(*base.blocks[0:4])
            head_norm = nn.ModuleDict(dict(pre=base.blocks[4], norm=base.norm_head))
            self.head_lin = nn.ModuleDict(dict(pool=base.global_pool, conv=base.conv_head, fc=base.classifier))
            c_h = base.blocks[3][-1].pw_proj.conv.out_channels                          # 256
        elif arch == "effv2_s2":
            if span == "s2-4":
                stem = nn.Sequential(base.stem, base.stages[0])
                body = nn.Sequential(*base.stages[1:4])
            elif span == "s3-4":
                stem = nn.Sequential(base.stem, base.stages[0], base.stages[1])
                body = nn.Sequential(*base.stages[2:4])
            else:
                stem = base.stem
                body = nn.Sequential(*base.stages[0:4])
            head_norm = nn.ModuleDict(dict(norm=base.norm))
            self.head_lin = nn.ModuleDict(dict(fc=base.head, fc_dist=base.head_dist))
            c_h = base.num_features                                                     # 288
        else:
            raise ValueError(arch)
        was_training = stem.training
        stem.eval()                     # probe in eval mode: a train-mode forward would update the pretrained BN stats
        with torch.no_grad():
            c_s = stem(torch.zeros(1, 3, 224, 224)).shape[1]
        stem.train(was_training)
        self.stem = stem
        if untied:
            self.bodies = nn.ModuleList([body] + [copy.deepcopy(body) for _ in range(K - 1)])
            self.head_norms = nn.ModuleList([head_norm] + [copy.deepcopy(head_norm) for _ in range(K - 1)])
        else:
            self.n_pass_bn = make_bn_per_pass(body, n_sets, self.state) + make_bn_per_pass(head_norm, n_sets,
                                                                                           self.state)
            self.bodies = nn.ModuleList([body])
            self.head_norms = nn.ModuleList([head_norm])
        self.fb = nn.Sequential(nn.Conv2d(c_h, c_s, 1, bias=False), nn.BatchNorm2d(c_s))
        self.alpha = nn.Parameter(torch.zeros(1, c_s, 1, 1))
        self.c_s, self.c_h, self.num_classes = c_s, c_h, num_classes

    # ----------------------------------------------------------------------- pieces
    def _body(self, k):
        return self.bodies[min(k, len(self.bodies) - 1)]

    def head(self, h, k):
        hn = self.head_norms[min(k, len(self.head_norms) - 1)]
        if self.arch == "mnv4_m":
            x = hn["pre"](h)                                  # conv 1x1 256 -> 960, BN_k, ReLU
            x = self.head_lin["pool"](x)
            x = hn["norm"](self.head_lin["conv"](x))          # conv 1x1 960 -> 1280, BN_k, ReLU
            return self.head_lin["fc"](x.flatten(1))
        x = hn["norm"](h).mean((2, 3))
        return (self.head_lin["fc"](x) + self.head_lin["fc_dist"](x)) / 2

    def feedback(self, h, s):
        f = self.fb(h)
        f = F.interpolate(f, size=s.shape[-2:], mode=self.up, **({} if self.up == "nearest" else
                                                                 dict(align_corners=False)))
        return self.alpha * f

    def run_pass(self, s, h_prev, k):
        self.state.k = k
        z = s if h_prev is None else s + self.feedback(h_prev, s)
        h = self._body(k)(z)
        return h, self.head(h, k)

    # ----------------------------------------------------------------------- forward
    def forward(self, x, K=None, return_all=False, tau=None, K_min=1, agree=False, return_feats=False):
        K = K or self.K
        s = self.stem(x)
        if tau is not None:
            return self._forward_exit(s, K, tau, K_min, agree)
        h, outs, feats = None, [], []
        for k in range(K):
            h, logits = self.run_pass(s, h, k)
            outs.append(logits)
            feats.append(h)
        self.state.k = 0
        if return_feats:
            return outs, feats
        return outs if return_all else outs[-1]

    @torch.no_grad()
    def _forward_exit(self, s, K_max, tau, K_min, agree=False):
        """Per-image entropy exit. Confident images leave; the batch shrinks; exited answers are frozen.
        agree=True ('entropy+agree'): additionally require the same argmax as the previous pass (earliest exit: 2)."""
        n = s.shape[0]
        final = s.new_zeros(n, self.num_classes)
        k_exit = torch.full((n,), K_max, dtype=torch.long, device=s.device)
        idx = torch.arange(n, device=s.device)
        h, prev = None, None
        for k in range(K_max):
            h, logits = self.run_pass(s[idx], h, k)
            ent = normalized_entropy(logits)
            done = (ent < tau) if k + 1 >= K_min else torch.zeros_like(ent, dtype=torch.bool)
            pred = logits.argmax(-1)
            if agree:
                done = done & (pred == prev) if prev is not None else torch.zeros_like(done)
            if k == K_max - 1:
                done = torch.ones_like(done)
            final[idx[done]] = logits[done]
            k_exit[idx[done]] = k + 1
            keep = ~done
            if not keep.any():
                break
            idx, h, prev = idx[keep], h[keep], pred[keep]
        self.state.k = 0
        return final, k_exit

    # ----------------------------------------------------------------------- export (phones)
    def export_modules(self):
        """Two graphs for the phone; the K-loop and the exit test live in app code (Kotlin).

        stem(img) -> s
        pass(s, h_prev, onehot[1, K]) -> (h, logits)
            per-pass BN = one affine table [K, C] selected by onehot (one file for every pass);
            pass 1 (onehot[0] = 1) switches the feedback off, so h_prev can be zeros.
        Eval mode only. Convert each with ai-edge-torch (TFLite) or ExecuTorch."""
        assert not self.untied, "export of the untied control is not supported"
        model = self.eval()

        class Stem(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = model.stem

            def forward(self, img):
                return self.stem(img)

        class Pass(nn.Module):
            def __init__(self):
                super().__init__()
                self.m = model

            def forward(self, s, h_prev, onehot):
                m = self.m
                m.state.onehot = onehot
                use_fb = (1.0 - onehot[:, :1])[:, :, None, None]
                z = s + use_fb * m.feedback(h_prev, s)
                h = m.bodies[0](z)
                logits = m.head(h, 0)  # head norms are PassBN: the onehot selects the set
                m.state.onehot = None
                return h, logits

        return Stem().eval(), Pass().eval()


# --------------------------------------------------------------------------- helpers
def normalized_entropy(logits):
    p = logits.float().softmax(-1)
    return -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(logits.shape[-1])


@torch.no_grad()
def exit_curve(all_logits, y, taus, K_min=1, agree=False):
    """tau sweep 'for free' from ONE forward with return_all=True (logits of every pass, [K] x [N, C]).
    Same rule as _forward_exit (exited answers frozen). Returns rows (tau, accuracy, mean exit pass E[k*])."""
    K, n = len(all_logits), y.shape[0]
    ent = torch.stack([normalized_entropy(o) for o in all_logits])          # [K, N]
    pred = torch.stack([o.argmax(-1) for o in all_logits])                  # [K, N]
    rows = []
    for tau in taus:
        ok = ent < tau
        ok[: K_min - 1] = False
        if agree:
            ok[0] = False
            ok[1:] &= pred[1:] == pred[:-1]
        ok[-1] = True
        k_star = ok.float().argmax(0)                                       # first pass that may exit
        acc = (pred[k_star, torch.arange(n)] == y).float().mean().item()
        rows.append((float(tau), acc, (k_star + 1).float().mean().item()))
    return rows


def deep_sup_loss(outs, y, weights="linear", label_smoothing=0.1):
    """Loss on the logits of every pass, weights 1:2:...:K normalised (or "mean")."""
    K = len(outs)
    w = [k + 1 for k in range(K)] if weights == "linear" else [1] * K
    tot = sum(w)
    return sum(wk / tot * F.cross_entropy(o, y, label_smoothing=label_smoothing) for wk, o in zip(w, outs))


def build_loop(arch="mnv4_m", **kw):
    return LoopMobile(arch, **kw)


def build_base(arch="mnv4_m", **kw):
    return timm.create_model(ARCHS[arch], **kw)
