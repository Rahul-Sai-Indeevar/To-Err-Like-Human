"""Generate every figure in ``docs/plots`` from the saved run artifacts.

Data sources
------------
* ``results/fi/**/results.json``      - archived FI supervised and SSL runs
* ``results/emoset/**/results.json``  - archived EmoSet supervised and SSL runs
* ``fi_results/*/results.json``       - live FI supervised runs (optional)
* ``fi_ssl_results/*/results.json``   - live FI semi-supervised runs (optional)
* ``emoset_results/*/results.json``   - live EmoSet runs and t-SNE checkpoints
* ``EmoSet_kaggle/EmoSet``            - real images for the t-SNE panels
* ``EmoSet_kaggle/EmoSet_splits``     - test manifest and class order

The t-SNE panel uses the 2048-d avg-pool features of the saved ResNet-50
checkpoints.  Feature extraction is cached under ``emoset_results/.tsne_cache``
so rerunning the script is fast.  Pass ``--skip-tsne`` to only redraw the
summary charts.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ARCHIVE_RESULTS = ROOT / "results"
EMOSET_RESULTS = ROOT / "emoset_results"
FI_RESULTS = ROOT / "fi_results"
FI_SSL_RESULTS = ROOT / "fi_ssl_results"
OUT = ROOT / "docs" / "plots"

EMOSET_ROOT = ROOT / "EmoSet_kaggle" / "EmoSet"
SPLITS_DIR = ROOT / "EmoSet_kaggle" / "EmoSet_splits"
TSNE_CACHE = EMOSET_RESULTS / ".tsne_cache"

WIDTH = 0.35
BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
GREEN = "#2ca02c"
RED = "#d62728"

ALPHAS = [0.0, 0.2, 1.0]
FI_SUPERVISED = {
    0.0: "fi_r50_a0",
    0.2: "fi_r50_a0.2",
    1.0: "fi_r50_a1.0",
}
EMOSET_SUPERVISED = {
    0.0: "emoset_r50_a0",
    0.2: "emoset_r50_a0.2",
    1.0: "emoset_r50_a1.0",
}
FI_SSL_RUNS = {
    80: {"ratio": "fi_ssl_n80_ratio"},
    800: {"ratio": "fi_ssl_n800_ratio", "fixed": "fi_ssl_n800_fixed"},
    1600: {"ratio": "fi_ssl_n1600_ratio"},
}
EMOSET_SSL_RUNS = {
    4000: {"ratio": "emoset_ssl_4000_ratio", "fixed": "emoset_ssl_4000_fixed"},
    8000: {"ratio": "emoset_ssl_8000_ratio", "fixed": "emoset_ssl_8000_fixed"},
}
PAPER_ACC = {
    "FI": {0.0: 67.3, 0.2: 67.3, 1.0: 65.7},
    "EmoSet": {0.0: 76.3, 0.2: 75.5, 1.0: 74.5},
}

# (checkpoint directory, results key, title) for the real t-SNE panels.
TSNE_PANELS = [
    ("emoset_r50_a0", "emoset_r50_a0", "CE (alpha = 0)"),
    ("emoset_r50_a1.0_results", "emoset_r50_a1.0", "CE + ListMLE (alpha = 1)"),
]
TSNE_CLASS_COLORS = {
    "amusement": "#1f77b4",
    "anger": "#d62728",
    "awe": "#17becf",
    "contentment": "#2ca02c",
    "disgust": "#8c564b",
    "excitement": "#ff7f0e",
    "fear": "#9467bd",
    "sadness": "#7f7f7f",
}


# ---------------------------------------------------------------------------
# Results loading
# ---------------------------------------------------------------------------
def load_results(base: Path, recursive: bool = False) -> dict[str, dict]:
    results = {}
    if not base.is_dir():
        return results
    paths = base.rglob("results.json") if recursive else base.glob("*/results.json")
    for path in sorted(paths):
        run_dir = path.parent
        key = run_dir.name
        if key.endswith("_results"):
            key = key[: -len("_results")]
        rec = json.loads(path.read_text())
        metrics = rec.get("test_argmax", {})
        results[key] = {
            "acc": metrics.get("acc"),
            "ecc": metrics.get("ecc"),
            "emc": metrics.get("emc"),
            "acc2": metrics.get("acc2"),
            "n_labeled": rec.get("n_labeled"),
            "rule": rec.get("rule"),
        }
    return results


def lookup(results: dict[str, dict], run_name: str, metric: str) -> float:
    value = results.get(run_name, {}).get(metric)
    if value is None:
        raise KeyError(f"missing {metric} for run {run_name}")
    return float(value)


def print_summary(results: dict[str, dict]):
    print(f"{'run':<30} {'ACC':>7} {'ECC':>7} {'EMC':>7} {'ACC2':>7}")
    for name, row in sorted(results.items()):
        if row["acc"] is None:
            continue
        print(f"{name:<30} {row['acc']:7.2f} {row['ecc']:7.2f} "
              f"{row['emc']:7.2f} {row['acc2']:7.2f}")


# ---------------------------------------------------------------------------
# Summary charts
# ---------------------------------------------------------------------------
def plot_supervised_metrics(results: dict[str, dict]):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(ALPHAS))
    for ax, metric, title in zip(axes, ["acc", "ecc", "emc"], ["ACC", "ECC", "EMC"]):
        fi_vals = [lookup(results, FI_SUPERVISED[a], metric) for a in ALPHAS]
        es_vals = [lookup(results, EMOSET_SUPERVISED[a], metric) for a in ALPHAS]
        ax.bar(x - WIDTH / 2, fi_vals, WIDTH, label="FI", color=BLUE, alpha=0.85)
        ax.bar(x + WIDTH / 2, es_vals, WIDTH, label="EmoSet", color=ORANGE, alpha=0.85)
        ax.set_xlabel("Alpha")
        ax.set_ylabel(title)
        ax.set_title(f"{title} by Alpha (Supervised)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a:.1f}" for a in ALPHAS])
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 100)
    fig.suptitle("Supervised metrics: FI vs EmoSet", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "supervised_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "supervised_metrics.png")


def plot_paper_vs_ours(results: dict[str, dict]):
    runs = [
        ("FI", 0.0, FI_SUPERVISED[0.0]),
        ("FI", 0.2, FI_SUPERVISED[0.2]),
        ("FI", 1.0, FI_SUPERVISED[1.0]),
        ("EmoSet", 0.0, EMOSET_SUPERVISED[0.0]),
        ("EmoSet", 0.2, EMOSET_SUPERVISED[0.2]),
        ("EmoSet", 1.0, EMOSET_SUPERVISED[1.0]),
    ]
    paper = [PAPER_ACC[ds][a] for ds, a, _ in runs]
    ours = [lookup(results, name, "acc") for _, _, name in runs]
    labels = [f"{ds}\n{'CE' if a == 0 else 'ListMLE'} α={a:.1f}" for ds, a, _ in runs]
    x = np.arange(len(runs))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - WIDTH / 2, paper, WIDTH, label="Paper target", color=GREEN, alpha=0.7)
    ax.bar(x + WIDTH / 2, ours, WIDTH, label="Reproduced", color=RED, alpha=0.85)
    for xi, value in zip(x, ours):
        ax.annotate(f"{value:.1f}", (xi + WIDTH / 2, value), ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("ACC (%)")
    ax.set_title("Paper targets vs reproduced accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(OUT / "paper_vs_ours_acc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "paper_vs_ours_acc.png")


def plot_ssl_panel(results: dict[str, dict], runs: dict, filename: str,
                   title: str, note: str | None = None):
    label_nums = sorted(runs)
    rules = ["ratio", "fixed"]
    rule_labels = {"ratio": "EMC-adaptive (ratio)", "fixed": "FixMatch (fixed)"}
    rule_colors = {"ratio": GREEN, "fixed": RED}
    x = np.arange(len(label_nums))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, metric_name in zip(axes, ["acc", "ecc", "emc"],
                                       ["ACC", "ECC", "EMC"]):
        for j, rule in enumerate(rules):
            vals = []
            for labels in label_nums:
                run_name = runs[labels].get(rule)
                vals.append(lookup(results, run_name, metric) if run_name else np.nan)
            offset = (j - 0.5) * WIDTH
            bars = ax.bar(x + offset, vals, WIDTH, label=rule_labels[rule],
                          color=rule_colors[rule], alpha=0.85)
            for bar, value in zip(bars, vals):
                if np.isfinite(value):
                    ax.annotate(f"{value:.1f}",
                                (bar.get_x() + bar.get_width() / 2, value),
                                ha="center", va="bottom", fontsize=7)
        ax.set_xlabel("Labeled Samples")
        ax.set_ylabel(metric_name)
        ax.set_title(f"{metric_name} by Label Num & Rule")
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in label_nums])
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, 100)

    fig.suptitle(title, fontsize=12)
    if note:
        fig.text(0.5, 0.93, note, ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.90) if note else None)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / filename)


# ---------------------------------------------------------------------------
# t-SNE on real EmoSet features
# ---------------------------------------------------------------------------
class SubsetDataset:
    def __init__(self, root: Path, rows, classes, transform):
        self.root = root
        self.rows = rows
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        from PIL import Image
        img = Image.open(self.root / row["path"]).convert("RGB")
        return self.transform(img), self.class_to_idx[row["label"].strip().lower()]


def load_classes() -> list[str]:
    with open(SPLITS_DIR / "classes.txt", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def balanced_test_rows(classes: list[str], n_per_class: int, seed: int):
    with open(SPLITS_DIR / "test.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_class = {c: [] for c in classes}
    for row in rows:
        label = row["label"].strip().lower()
        if label in by_class:
            by_class[label].append(row)

    rng = np.random.RandomState(seed)
    chosen = []
    for c in classes:
        cand = by_class[c]
        k = min(n_per_class, len(cand))
        idx = rng.choice(len(cand), size=k, replace=False)
        chosen.extend(cand[i] for i in sorted(idx))
    return chosen


def load_best_state_dict(run_dir: Path) -> dict:
    """Load a best.pt, falling back to best.pt.zip for older torch archives."""
    import torch

    errors = []
    for path in [run_dir / "best.pt", run_dir / "best.pt.zip"]:
        if not path.is_file():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model" in state and "fc.weight" not in state:
                state = state["model"]
            if not isinstance(state, dict) or "fc.weight" not in state:
                raise ValueError("not a ResNet state dict")
            return state
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    raise RuntimeError(f"could not load a best checkpoint for {run_dir.name}: "
                       + "; ".join(errors))


def extract_features(run_dir: Path, rows, classes, batch_size: int,
                     num_workers: int, cache_dir: Path, seed: int):
    import torch
    from torch.utils.data import DataLoader
    from ecc.data import build_transforms
    from ecc.models import build_model

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "best.pt.zip"
    cache_path = cache_dir / (
        f"{run_dir.name}_n{len(rows)}_seed{seed}_m{int(ckpt.stat().st_mtime)}.npz"
    )
    if cache_path.is_file():
        cached = np.load(cache_path)
        print(f"[cache] {run_dir.name}: {cache_path.name}")
        return cached["features"], cached["logits"], cached["labels"]

    print(f"[extract] {run_dir.name}: {len(rows)} images")
    model = build_model("resnet50", len(classes), pretrained=False)
    model.load_state_dict(load_best_state_dict(run_dir))
    model.eval()

    pooled: list = []

    def capture_pool(_module, _inputs, output):
        pooled.append(output.flatten(1).detach().cpu())

    hook = model.avgpool.register_forward_hook(capture_pool)
    ds = SubsetDataset(EMOSET_ROOT, rows, classes,
                       build_transforms(False, 224, 256))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=False)
    logits_all, labels_all = [], []
    started, seen = time.time(), 0
    with torch.inference_mode():
        for step, (images, labels) in enumerate(dl, start=1):
            logits = model(images)
            logits_all.append(logits.detach().cpu())
            labels_all.append(labels)
            seen += len(labels)
            if step % 10 == 0 or seen == len(rows):
                elapsed = time.time() - started
                rate = seen / max(elapsed, 1e-9)
                eta = (len(rows) - seen) / max(rate, 1e-9)
                print(f"  {seen}/{len(rows)}  {rate:.1f} img/s  "
                      f"elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m", flush=True)

    hook.remove()
    features = torch.cat(pooled).numpy().astype(np.float32)
    logits = torch.cat(logits_all).numpy().astype(np.float32)
    labels = torch.cat(labels_all).numpy().astype(np.int64)
    np.savez(cache_path, features=features, logits=logits, labels=labels)
    print(f"[cache] wrote {cache_path}")
    return features, logits, labels


def embed(features: np.ndarray, seed: int = 7) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    x = np.asarray(features, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    n_components = min(50, x.shape[0] - 1, x.shape[1])
    if n_components > 2:
        x = PCA(n_components=n_components, random_state=0).fit_transform(x)
    return TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca",
                max_iter=1000, random_state=seed).fit_transform(x)


def silhouette(embedding: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import silhouette_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(silhouette_score(embedding, labels))


def test_acc(run_dir: Path):
    path = run_dir / "results.json"
    if not path.is_file():
        return None
    try:
        return float(json.loads(path.read_text())["test_argmax"]["acc"])
    except (KeyError, ValueError, TypeError):
        return None


def plot_tsne(results: dict[str, dict], n_per_class: int, seed: int,
              tsne_seed: int, batch_size: int, num_workers: int,
              cache_dir: Path):
    from ecc.emotion import POSITIVE

    classes = load_classes()
    rows = balanced_test_rows(classes, n_per_class, seed)
    print(f"EmoSet t-SNE subset: {len(rows)} images, {len(classes)} classes")
    class_idx = {c: i for i, c in enumerate(classes)}
    polarity = np.array([1 if c.lower() in POSITIVE else -1 for c in classes])
    sample_polarity = np.array(
        [polarity[class_idx[r["label"].strip().lower()]] for r in rows]
    )

    fig, axes = plt.subplots(1, len(TSNE_PANELS), figsize=(5.8 * len(TSNE_PANELS), 5.2))
    if len(TSNE_PANELS) == 1:
        axes = [axes]

    for ax, (run_name, result_key, title) in zip(axes, TSNE_PANELS):
        run_dir = EMOSET_RESULTS / run_name
        features, logits, labels = extract_features(
            run_dir, rows, classes, batch_size, num_workers, cache_dir, seed
        )
        emb = embed(features, seed=tsne_seed)

        for cls in classes:
            mask = labels == class_idx[cls]
            pol = "positive" if polarity[class_idx[cls]] > 0 else "negative"
            ax.scatter(emb[mask, 0], emb[mask, 1], s=15,
                       marker="o" if pol == "positive" else "^",
                       color=TSNE_CLASS_COLORS.get(cls, "#333333"),
                       alpha=0.72, linewidths=0)
        acc = results.get(result_key, {}).get("acc")
        s_cls = silhouette(emb, labels)
        s_pol = silhouette(emb, sample_polarity)
        subtitle = f"test ACC {acc:.1f}%" if acc is not None else "test ACC n/a"
        subtitle += f"  |  2-D silhouette: class {s_cls:.2f}, polarity {s_pol:.2f}"
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        pred = logits.argmax(1)
        print(f"  subset accuracy {run_name}: {(pred == labels).mean() * 100:.2f}% "
              f"(n={len(labels)})")

    class_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               markerfacecolor=TSNE_CLASS_COLORS.get(c, "#333333"),
               markeredgewidth=0, label=c)
        for c in classes
    ]
    polarity_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               markerfacecolor="#555555", markeredgewidth=0, label="positive"),
        Line2D([0], [0], marker="^", linestyle="", markersize=7,
               markerfacecolor="#555555", markeredgewidth=0, label="negative"),
    ]
    fig.legend(handles=class_handles + polarity_handles, loc="lower center",
               ncol=5, frameon=False, fontsize=8,
               title="Class (colour) / polarity (marker)", title_fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("t-SNE of ResNet-50 penultimate features on EmoSet test images: "
                 "CE vs CE + ListMLE", fontsize=12, y=1.02)
    fig.text(0.5, 0.955,
             f"Real features: ResNet-50 avg-pool layer, EmoSet test split, "
             f"{len(rows)} class-balanced images ({len(rows)//len(classes)}/class); "
             f"PCA-50 then t-SNE.", ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=(0, 0.10, 1, 0.91))
    fig.savefig(OUT / "tsne_fig4.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "tsne_fig4.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-tsne", action="store_true",
                   help="only redraw the summary charts")
    p.add_argument("--tsne-n-per-class", type=int, default=300,
                   help="class-balanced EmoSet test images for t-SNE (default 300)")
    p.add_argument("--tsne-seed", type=int, default=7, help="t-SNE random_state")
    p.add_argument("--sample-seed", type=int, default=0, help="t-SNE subset seed")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers (0 is safest on Windows)")
    p.add_argument("--threads", type=int, default=0,
                   help="torch CPU threads; 0 keeps the torch default")
    p.add_argument("--cache-dir", type=Path, default=TSNE_CACHE)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)

    fi = load_results(ARCHIVE_RESULTS / "fi", recursive=True)
    fi.update(load_results(FI_RESULTS))
    fi.update(load_results(FI_SSL_RESULTS))
    es = load_results(ARCHIVE_RESULTS / "emoset", recursive=True)
    es.update(load_results(EMOSET_RESULTS))
    results = {**fi, **es}

    print("=== Saved results ===")
    print_summary(results)

    OUT.mkdir(parents=True, exist_ok=True)

    plot_supervised_metrics(results)
    plot_paper_vs_ours(results)
    plot_ssl_panel(
        results, EMOSET_SSL_RUNS, "ssl_results.png",
        "EmoSet semi-supervised results by label budget and threshold rule",
        note="Run labels come from directory names; saved metadata records "
             "n_labeled=800 and rule=ratio for all four runs.",
    )
    plot_ssl_panel(
        results, FI_SSL_RUNS, "ssl_fi_results.png",
        "FI semi-supervised results by label budget and threshold rule",
        note="The fixed-threshold run is available only at 800 labels.",
    )

    if not args.skip_tsne:
        plot_tsne(results, args.tsne_n_per_class, args.sample_seed,
                  args.tsne_seed, args.batch_size, args.num_workers,
                  args.cache_dir)

    print("\nAll plots saved to", OUT)
    print([p.name for p in sorted(OUT.glob("*.png"))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
