# To Err Like Human · Haar Wavelet Study

This project studies how image frequencies affect visual emotion recognition. The baseline predicts one of eight emotions that a photograph can evoke. Exact-label accuracy counts correct predictions. **Emotion Confusion Confidence (ECC)** also gives partial credit when the prediction is emotionally close to the reference label. **Emotional Misclassification Confidence (EMC)** measures closeness among the mistakes.

The signal-processing experiments start with a spatial FFT low-pass sweep, then test how a two-level Haar filter bank separates coarse structure from signed detail. The final comparison feeds those components to two independent branches and compares them against an equal-capacity model whose two branches both receive RGB.

## Repository structure

| Path | What lives here |
|---|---|
| [`src/ecc/`](src/ecc/) | Reusable Python package. [Emotion costs and ordering](src/ecc/emotion.py), [metrics](src/ecc/metrics.py), and [ranking loss](src/ecc/losses.py) define how the project trains and scores predictions. [Supervised](src/ecc/supervised.py), [semi-supervised](src/ecc/ssl.py), and [evaluation](src/ecc/evaluate.py) modules implement the baseline entry points. |
| [`src/ecc/spatial_frequency.py`](src/ecc/spatial_frequency.py) | Two-dimensional FFT filtering on the pixel grid. The low-pass path multiplies each channel’s spectrum by a radial Butterworth response and transforms it back to pixels. |
| [`src/ecc/wavelets.py`](src/ecc/wavelets.py) | Orthonormal Haar analysis and synthesis, multilevel decomposition, coarse and signed-detail reconstruction, and the matched recognition models. |
| [`configs/`](configs/) | YAML configurations for data paths, optimization, model settings, and the primary wavelet comparison. Use [`wavelet_study.yaml`](configs/wavelet_study.yaml) to see the dataset split paths, methods, seeds, and training budget. |
| [`scripts/`](scripts/) | Experiment entry points. [Haar diagnostics](scripts/run_wavelet_sp_checks.py) verify tone response, alias cancellation, and grid averaging. [Wavelet training](scripts/run_wavelet_study.py) fits the paired classifiers, and the [spatial-frequency runner](scripts/run_fft_lowpass.py) evaluates archived checkpoints on filtered inputs. |
| [`tests/`](tests/) | Checks for metric and loss behavior, transform identities, and training and checkpoint workflows. |
| [`docs/wavelet_study/`](docs/wavelet_study/) | The [training protocol](docs/wavelet_study/STUDY_PLAN.md), [signal-processing derivations](docs/wavelet_study/SIGNAL_PROCESSING.md), [filter measurements](docs/wavelet_study/wavelet_sp_experiments.md), and [recognition findings](results/wavelet/summary.csv). |
| [`docs/plots/`](docs/plots/) | Generated supervised, semi-supervised, and t-SNE figures. Rebuild them with [`scripts/generate_plots.py`](scripts/generate_plots.py). |
| [`results/`](results/) | Saved FI and EmoSet runs, spatial FFT, and wavelet measurements with plots, seed tables, and input fingerprints. |
| [`pyproject.toml`](pyproject.toml) | Package dependencies, command-line entry points, and test discovery settings. |
| `data/`, `runs/`, `outputs/`, `work/` | Local datasets, checkpoints, generated outputs, and temporary files. These directories are Git-ignored. |

## Results and plots

### 1. Baseline paper reproduction

The FI and EmoSet tables report historical single runs in percent. ACC measures exact-label accuracy, ACC2 measures polarity accuracy, and the supervised table lists the paper's ACC, ECC, and EMC alongside the reproduced values. Values are rounded from the run `results.json` files archived under `results/fi/` and `results/emoset/`; each folder also has a flat `all_results.csv` table. The FI baseline used a separate split from the matched-capacity Haar study below. [Paper implementation](https://github.com/ZhaoChenxi-nku/ECC) · [Prepared inputs](docs/DATA.md)

#### Supervised learning (paper Table 4)

| Dataset | Loss | Alpha | ACC | ECC | EMC | ACC2 | Paper ACC / ECC / EMC |
|---------|------|-------|-----|-----|-----|------|----------------------|
| FI | CE | 0.0 | 62.47 | 73.42 | 48.39 | 84.70 | 67.3 / 77.0 / 51.5 |
| FI | ListMLE | 0.2 | 62.09 | 74.39 | 55.92 | 87.69 | 67.3 / 77.5 / 54.9 |
| FI | ListMLE | 1.0 | 60.05 | 72.90 | 54.95 | 87.52 | 65.7 / 76.2 / 57.3 |
| EmoSet | CE | 0.0 | 76.00 | 84.00 | 57.39 | 93.75 | 76.3 / 84.0 / 58.5 |
| EmoSet | ListMLE | 0.2 | 75.01 | 83.61 | 59.97 | 94.06 | 75.5 / 84.1 / 60.1 |
| EmoSet | ListMLE | 1.0 | 73.87 | 82.92 | 60.69 | 93.67 | 74.5 / 83.3 / 61.3 |

On FI, adding ListMLE at α = 0.2 raised EMC from 48.39% to 55.92%, while exact-label accuracy went from 62.47% to 62.09%.

On EmoSet, CE has the highest exact accuracy (76.00%). ListMLE at α = 0.2 raises EMC from 57.39% to 59.97% and ACC2 from 93.75% to 94.06%, at a cost of about one ACC point. At α = 1.0, EMC reaches 60.69% but ACC falls to 73.87%.

![Paper and reproduced accuracy for FI and EmoSet across the three supervised settings](docs/plots/paper_vs_ours_acc.png)

![Supervised ACC, ECC, and EMC for FI and EmoSet by alpha](docs/plots/supervised_metrics.png)

![t-SNE of ResNet-50 penultimate features on EmoSet test images](docs/plots/tsne_fig4.png)

The t-SNE panels use real features from the CE and CE + ListMLE checkpoints (2,400 class-balanced EmoSet test images; PCA-50 then t-SNE). The CE model has slightly tighter exact-class structure (2-D silhouette 0.20 vs 0.18), while the ListMLE model separates positive from negative emotions better (0.36 vs 0.31).

#### Semi-supervised learning (paper Section 4.2.1)

| Dataset | Labels | Rule | ACC | ECC | EMC | ACC2 |
|---------|--------|------|-----|-----|-----|------|
| FI | 80 | ratio | 29.08 | 48.94 | 45.24 | 69.00 |
| FI | 800 | ratio | 34.11 | 53.28 | 48.43 | 71.01 |
| FI | 800 | fixed | 38.94 | 56.14 | 46.01 | 72.68 |
| FI | 1600 | ratio | 32.41 | 51.30 | 45.38 | 69.97 |
| EmoSet | 4000* | fixed* | 27.66 | 48.00 | 46.09 | 65.02 |
| EmoSet | 4000* | ratio* | 45.77 | 61.63 | 48.35 | 77.66 |
| EmoSet | 8000* | fixed* | 39.54 | 56.87 | 47.20 | 73.00 |
| EmoSet | 8000* | ratio* | 44.87 | 60.70 | 47.26 | 75.89 |

`fixed` uses the FixMatch threshold, and `ratio` uses the EMC-adaptive threshold. At 800 labeled FI examples, the fixed rule had higher ACC and ECC, while the adaptive rule had higher EMC. The 1,600-label adaptive run did not improve on 800 labels (32.41% vs 34.11% ACC), and the 80-label adaptive run reached 29.08%. Fixed-threshold FI runs are available only at 800 labels.

![EmoSet semi-supervised ACC, ECC, and EMC by threshold rule and label budget](docs/plots/ssl_results.png)

![FI semi-supervised ACC, ECC, and EMC by threshold rule and label budget](docs/plots/ssl_fi_results.png)

The saved EmoSet plot shows the 4,000- and 8,000-label runs for both rules. The run labels come from the directory names; the metadata caveat below applies.

**EmoSet SSL metadata caveat (\*).** The EmoSet label counts and rules above come from the run directory names. Their saved `config.json` and `results.json` files all record `n_labeled: 800` and `rule: ratio`, and every `history.jsonl` shows the adaptive threshold moving from 0.95 to 0.98. The 4,000/8,000 and fixed comparisons are therefore not verified by the saved metadata. Treat these as 800-label adaptive runs until they are rerun with explicit `--set ssl.n_labeled=... ssl.rule=...` overrides.

**Why the EmoSet SSL scores are low.** The saved configs and results record only 800 labels (100 per class), not the 4,000/8,000 in the directory names. They also record the FI threshold constant `eps=0.5` instead of the EmoSet value `eps=0.4`. With EMC around 0.42–0.45, the threshold update clips to `tau_max=0.98` after the first epoch, so few pseudo-labels are retained. The 50-epoch schedule is also short: validation accuracy drops to 9–17% early and only recovers to about 45% by the final epoch, with pseudo-label accuracy around 60%. The 4,000-fixed run is an additional EMA/checkpoint-selection outlier: on a 160-image spot check, its final raw model scored about 41% while the saved EMA-best checkpoint scored about 28%; the other three runs had raw/EMA gaps within about 2 points.

### 2. Spatial FFT low-pass filtering

The same three frozen cross-entropy models evaluated **17,715 full EmoSet test photos**. Mean ECC was about **80.2%** on clean inputs, **45.74%** at a cutoff of **0.05 cycles/pixel**, and **71.87%** at **0.20 cycles/pixel**. Lower cutoffs suppress more fine detail. [Full sweep and conditions](results/README.md) · [Results table](results/fft/summary.csv)

![Spatial frequency response on frozen EmoSet models](results/fft/lowpass_ecc.png)

### 3. Haar filter-bank diagnostics

The Haar transform splits squared signal energy among its bands. Across 99 controlled tone cases the measured energy fractions matched theory to floating-point precision. The two reconstructed paths contributed opposite signs at the folded FFT bin and canceled when added. Averaging the 16 possible 4 × 4 grid alignments reduced measured shift error to **0%** for the tested one-pixel circular shift across **534** FI, EmoSet, and ArtPhoto crops. These measurements describe filtering, and use the [saved diagnostics](results/wavelet/wavelet_sp_results.json).

![Measured Haar frequency response, alias cancellation, grid averaging, and noise retention](results/wavelet/wavelet_sp_checks.png)

### 4. Matched-capacity Haar recognition

The primary comparison pairs eight training seeds per dataset and gives both models the same parameter count. The table uses mean held-out ECC.

| Dataset | RGB + RGB | Coarse + detail | Haar − RGB | Paired 95% interval |
|---|---:|---:|---:|---:|
| FI | 66.33% | 63.31% | −3.02 points | [−4.12, −1.92] |
| EmoSet subset | 73.10% | 68.95% | −4.15 points | [−4.85, −3.45] |
| ArtPhoto | 51.62% | 50.66% | −0.97 points | [−2.71, +0.78] |

The fixed Haar split scored lower on FI and the EmoSet subset. ArtPhoto’s paired interval includes zero. The recognition experiment used the original fixed grid. The 16-grid average was evaluated in the filter diagnostics above. [Per-seed results](results/wavelet/seed_results.csv) · [Paired effects](results/wavelet/summary.csv)

![Paired ECC differences for the Haar fusion and matched RGB models](results/wavelet/primary_effects.png)

## Quick start

Create a Python environment, activate it, then run these commands from this folder. Install a matching CUDA-enabled PyTorch and torchvision build in that environment for GPU experiments.

```console
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/run_wavelet_sp_checks.py --synthetic-only --output runs/haar_demo
```

The last command verifies the 99 tone cases, folded FFT-bin cancellation, and the grid-averaged FIR identity on CPU with synthetic inputs.

## Reproduce the presentation experiments

### 1. Reproduce the four historical FI comparisons

With labeled images organized by class, create splits with `ecc-splits --root data/FI --out data/FI_splits` if you have no existing manifests. Preserve your recorded split when reproducing the historical table. The config paths can also point to the prepared image root and manifests in another checkout.

```console
ecc-train --config configs/fi_resnet50.yaml --set loss.alpha=0.0 output_dir=runs/fi_ce
ecc-train --config configs/fi_resnet50.yaml --set loss.alpha=0.2 output_dir=runs/fi_rank
ecc-ssl --config configs/ssl_fi.yaml --set ssl.rule=fixed output_dir=runs/fi_fixed
ecc-ssl --config configs/ssl_fi.yaml --set ssl.rule=ratio output_dir=runs/fi_emc
```

These were historical single runs. The paper's human-preference study and S²-VER results are cited in the slides.

### 2. Reproduce the FFT low-pass curve

Prepare a directory with `classes.txt`, `test.csv`, and the 192 × 192 RGB source images. Pass the three archived CE `best.pt` files. The runner follows the original 160 × 160 center crop, applies the order-2 filter per RGB channel, clips reconstructed pixel values to [0, 255], and evaluates the same checkpoints on all seven input conditions. `--limit 32 --device cpu` is a quick input check using the first 32 manifest rows.

```console
python scripts/run_fft_lowpass.py --dataset data/emoset_full --checkpoints checkpoints/ce_seed0/best.pt checkpoints/ce_seed1/best.pt checkpoints/ce_seed2/best.pt --out runs/fft_lowpass
python scripts/plot_fft_ecc.py --input runs/fft_lowpass/results.json
```

The original checkpoint and test manifest hashes are in [FFT fingerprints](results/fft/input_fingerprints.json).

### 3. Reproduce the Haar diagnostics and paired training

Copy [the wavelet config](configs/wavelet_study.yaml) to `local/wavelet.yaml` and set its three dataset paths. Absolute paths can reuse prepared datasets in the original checkout. Each dataset directory contains its own `classes.txt`, `train.csv`, `val.csv`, and `test.csv`. A split CSV has `path,label` columns, with image paths relative to its dataset directory.

```console
python scripts/run_wavelet_sp_checks.py --config local/wavelet.yaml --output runs/haar_checks
python scripts/run_wavelet_study.py --config local/wavelet.yaml --out runs/wavelet --device cuda
```

Haar diagnostics perform no training. The real-crop run uses the fixed test rows selected per class by the recorded seed. The training entry point runs the **48 fits in the reported comparison** (two methods × eight seeds × three datasets), selecting the best clean validation ECC before evaluating test. It verifies completed checkpoint identities on retry. A partial fit restarts from its recorded initialization. `--stage train` followed by `--stage evaluate` separates fitting from held-out evaluation. [Dataset and checkpoint locations](docs/DATA.md) · [Theory and protocol](docs/wavelet_study/SIGNAL_PROCESSING.md)

### 4. Regenerate the result figures

`scripts/generate_plots.py` is the single figure entry point. It reads the archived `results/fi/` and `results/emoset/` runs (and, when present, live `fi_results/`, `fi_ssl_results/`, and `emoset_results/` directories), writes the summary charts into `docs/plots/`, and extracts the real EmoSet t-SNE features from the saved ResNet-50 checkpoints.

```console
python scripts/generate_plots.py
python scripts/generate_plots.py --skip-tsne          # summary charts only
python scripts/generate_plots.py --tsne-n-per-class 100
```

t-SNE features are cached under `emoset_results/.tsne_cache`, so later runs only rerun the projection. The EmoSet t-SNE needs the images referenced by `EmoSet_kaggle/EmoSet_splits/test.csv`; set `--cache-dir` to reuse features from another location.
