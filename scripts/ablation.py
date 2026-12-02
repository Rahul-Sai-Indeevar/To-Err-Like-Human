"""ablation: Flat Haar vs. Unmixed Haar vs. Frozen-Haar+1x1 vs. Learned-3x3+1x1.

Usage:
  python scripts/ablation.py --dataset data/wavelet/emoset --out runs/
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ecc import experiment_data as shared
from ecc.emotion import build_cost_matrix, polarity_vector
from ecc.seed_statistics import paired_seed_summary
from ecc.wavelets import haar_analysis2d, haar_decompose

ARMS = ("flat_haar", "deep_unmixed_haar", "frozen_haar_1x1", "learned_3x3_1x1")
LABELS = {
    "flat_haar": "1. Flat Haar\n+ Linear",
    "deep_unmixed_haar": "2. Deep Haar\n(No 1×1 Mix)",
    "frozen_haar_1x1": "3. Frozen Haar\n+ 1×1 ResNet",
    "learned_3x3_1x1": "4. Learned 3×3\n+ 1×1 ResNet",
}


class HaarSpatialConv(nn.Module):
    """Depthwise 3x3 bank initialized to exact 2x2 orthonormal Haar [LL, LH, HL, HH]."""

    def __init__(self, channels: int, stride: int = 1, learnable: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(
            channels, 4 * channels, kernel_size=3, stride=stride,
            padding=1, groups=channels, bias=False,
        )
        haar_2x2 = 0.5 * torch.tensor([
            [[1.0, 1.0], [1.0, 1.0]],    # LL
            [[1.0, -1.0], [1.0, -1.0]],  # LH
            [[1.0, 1.0], [-1.0, -1.0]],  # HL
            [[1.0, -1.0], [-1.0, 1.0]],  # HH
        ])
        with torch.no_grad():
            self.conv.weight.zero_()
            # Placing 2x2 Haar at [1:3, 1:3] with pad=1 matches haar_analysis2d exactly.
            self.conv.weight[:, 0, 1:3, 1:3] = haar_2x2.repeat(channels, 1, 1)
        self.conv.weight.requires_grad_(learnable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FlatHaarLinear(nn.Module):
    """Arm 1: 3-level Haar subband mean + RMS energy descriptors + linear head."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        # 3 levels -> 1 LL + 9 detail bands = 10 bands * 3 RGB * 2 stats (mean, rms) = 60
        self.bn = nn.BatchNorm1d(60)
        self.fc = nn.Linear(60, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pyr = haar_decompose(x.float(), levels=3)
        bands = [pyr.approximation] + [
            b for d in pyr.details for b in (d.lh, d.hl, d.hh)
        ]
        feats = []
        for b in bands:
            feats.append(b.mean(dim=(-2, -1)))
            feats.append((b.square().mean(dim=(-2, -1)) + 1e-8).sqrt())
        return self.fc(self.bn(torch.cat(feats, dim=1)))


class DeepUnmixedHaar(nn.Module):
    """Arm 2: 3-stage frozen Haar cascade + BN + ReLU without 1x1 channel mixing."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.s1 = nn.Sequential(HaarSpatialConv(3, stride=2, learnable=False), nn.BatchNorm2d(12), nn.ReLU(inplace=True))
        self.s2 = nn.Sequential(HaarSpatialConv(12, stride=2, learnable=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.s3 = nn.Sequential(HaarSpatialConv(48, stride=2, learnable=False), nn.BatchNorm2d(192), nn.ReLU(inplace=True))
        self.fc = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.s3(self.s2(self.s1(x)))
        return self.fc(h.mean(dim=(-2, -1)))


class HaarMixBlock(nn.Module):
    """Residual block: (Frozen Haar OR Haar-init Learned 3x3) + learned 1x1 channel mixing."""

    def __init__(self, c_in: int, c_out: int, stride: int, learn_spatial: bool):
        super().__init__()
        self.spatial = HaarSpatialConv(c_in, stride=stride, learnable=learn_spatial)
        self.bn1 = nn.BatchNorm2d(4 * c_in)
        self.mix = nn.Conv2d(4 * c_in, c_out, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride > 1 or c_in != c_out:
            pool = nn.AvgPool2d(kernel_size=stride, stride=stride) if stride > 1 else nn.Identity()
            self.skip = nn.Sequential(pool, nn.Conv2d(c_in, c_out, kernel_size=1, bias=False), nn.BatchNorm2d(c_out))
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.mix(F.relu(self.bn1(self.spatial(x)), inplace=True)))
        return F.relu(out + self.skip(x), inplace=True)


class HaarMixResNet(nn.Module):
    """Arms 3 & 4: Identical 4-stage residual topology; toggles spatial learning only."""

    def __init__(self, learn_spatial: bool, num_classes: int = 8, widths=(32, 64, 128, 192)):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stages = nn.Sequential(
            HaarMixBlock(3, c1, stride=2, learn_spatial=learn_spatial),
            HaarMixBlock(c1, c2, stride=2, learn_spatial=learn_spatial),
            HaarMixBlock(c2, c3, stride=2, learn_spatial=learn_spatial),
            HaarMixBlock(c3, c4, stride=2, learn_spatial=learn_spatial),
        )
        self.fc = nn.Linear(c4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.stages(x).mean(dim=(-2, -1)))


def build_arm(arm: str, seed: int, num_classes: int = 8) -> nn.Module:
    shared.seed_everything(seed)
    if arm == "flat_haar":
        return FlatHaarLinear(num_classes)
    if arm == "deep_unmixed_haar":
        return DeepUnmixedHaar(num_classes)
    if arm == "frozen_haar_1x1":
        return HaarMixResNet(learn_spatial=False, num_classes=num_classes)
    if arm == "learned_3x3_1x1":
        return HaarMixResNet(learn_spatial=True, num_classes=num_classes)
    raise ValueError(f"Unknown arm: {arm}")


def verify_identities() -> None:
    """Prove exact Haar equivalence at Step 0 and bit-identical Arm 3 vs Arm 4 init."""
    x = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    conv = HaarSpatialConv(3, stride=2, learnable=False).double()
    bands = haar_analysis2d(x)
    expected = torch.stack((bands.ll, bands.lh, bands.hl, bands.hh), dim=2).flatten(1, 2)
    if not torch.allclose(conv(x), expected, atol=1e-14):
        raise RuntimeError("HaarSpatialConv does not match haar_analysis2d!")
    m_frozen = build_arm("frozen_haar_1x1", seed=15).eval()
    m_learned = build_arm("learned_3x3_1x1", seed=15).eval()
    for (k1, v1), (k2, v2) in zip(m_frozen.state_dict().items(), m_learned.state_dict().items()):
        if k1 != k2 or not torch.equal(v1, v2):
            raise RuntimeError(f"Epoch-0 state mismatch between Arm 3 and Arm 4 at {k1}")


def train_and_eval(arm: str, seed: int, images: shared.Images, plans, classes, epochs: int, batch_size: int):
    model = build_arm(arm, seed, len(classes)).to(images.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp = images.device.type == "cuda"
    scaler = torch.amp.GradScaler(images.device.type, enabled=amp)
    W, polarity = build_cost_matrix(classes), polarity_vector(classes)

    best_ecc, best_state = -np.inf, None
    for order, crop, flip in plans:
        model.train()
        for start in range(0, len(order), batch_size):
            stop = min(len(order), start + batch_size)
            x, y = images.batch("train", order[start:stop], crop[start:stop], flip[start:stop])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        vp, vy = shared.predict(model, images, "val", batch_size, amp)
        val = shared.evaluate(vp, vy, W, polarity)
        if val["ecc"] > best_ecc:
            best_ecc = val["ecc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tp, ty = shared.predict(model, images, "test", batch_size, amp)
    test_metrics = shared.evaluate(tp, ty, W, polarity)
    return {"arm": arm, "seed": seed, "trainable_params": n_params, "val_ecc": best_ecc, **test_metrics}, model.cpu()


def save_slide_figure(rows: list[dict], learned_model: nn.Module, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, layout="constrained")
    means = [np.mean([r["ecc"] for r in rows if r["arm"] == arm]) for arm in ARMS]
    stds = [np.std([r["ecc"] for r in rows if r["arm"] == arm], ddof=1) if sum(r["arm"] == arm for r in rows) > 1 else 0.0 for arm in ARMS]
    colors = ["#8A9A9E", "#A34D30", "#096D71", "#142C38"]

    bars = ax1.bar([LABELS[a] for a in ARMS], means, yerr=stds, capsize=4, color=colors, width=0.58)
    for bar, m in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, m + 0.8, f"{m:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax1.set_ylabel("Mean Test ECC (%)")
    ax1.set_title("Where ResNet's Gain Over Haar Actually Comes From")
    ax1.set_ylim(30, max(means) + 8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.2)

    # Panel 2: Compare initial 2x2 Haar vs learned 3x3 Stage-1 luminance kernels
    init_w = HaarSpatialConv(3, stride=2, learnable=False).conv.weight[:4, 0].detach().numpy()
    learned_w = learned_model.stages[0].spatial.conv.weight[:4, 0].detach().numpy()
    canvas = np.zeros((2 * 4 - 1, 4 * 4 - 1))
    for col in range(4):
        canvas[0:3, col * 4:col * 4 + 3] = init_w[col] / (np.abs(init_w[col]).max() + 1e-8)
        canvas[4:7, col * 4:col * 4 + 3] = learned_w[col] / (np.abs(learned_w[col]).max() + 1e-8)
    im = ax2.imshow(canvas, cmap="RdBu_r", vmin=-1, vmax=1)
    ax2.set_yticks([1, 5], ["Epoch 0\n(Exact Haar)", "Trained\n(Learned 3×3)"])
    ax2.set_xticks([1, 5, 9, 13], ["LL", "LH", "HL", "HH"])
    ax2.set_title("Stage-1 Spatial Kernels (Red Channel)")
    fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.03)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("data/wavelet/emoset"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/slide24"))
    args = ap.parse_args()

    verify_identities()
    classes = [c.strip() for c in (args.dataset / "classes.txt").read_text(encoding="utf-8-sig").splitlines() if c.strip()]
    datasets, _ = shared.load_dataset(args.dataset, classes, shared.SPLITS)
    images = shared.Images(datasets, torch.device(args.device), preload=True)

    rows, last_learned = [], None
    for seed in args.seeds:
        plans, _ = shared.augmentation_plan(len(datasets["train"][1]), args.epochs, seed)
        for arm in ARMS:
            rec, model = train_and_eval(arm, seed, images, plans, classes, args.epochs, args.batch_size)
            rows.append(rec)
            if arm == "learned_3x3_1x1":
                last_learned = model
            print(f"seed={seed} | {arm:<18} | params={rec['trainable_params']:>7} | ECC={rec['ecc']:.2f}% | ACC={rec['acc']:.2f}% | EMC={rec['emc']:.2f}%", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "ablation_results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_arm = {arm: [r["ecc"] for r in rows if r["arm"] == arm] for arm in ARMS}
    summary = {
        "mean_ecc": {arm: float(np.mean(vals)) for arm, vals in by_arm.items()},
        "mixing_gain_vs_unmixed": paired_seed_summary(by_arm["deep_unmixed_haar"], by_arm["frozen_haar_1x1"]),
        "learned_spatial_vs_frozen_haar": paired_seed_summary(by_arm["frozen_haar_1x1"], by_arm["learned_3x3_1x1"]),
    }
    shared.atomic_json(args.out / "summary.json", summary)
    save_slide_figure(rows, last_learned, args.out / "ablation.png")
    print(f"Saved table, paired stats, and figure to {args.out.resolve()}")


if __name__ == "__main__":
    main()