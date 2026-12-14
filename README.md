# vesuvius-windsync

**Length-Weighted Helmholtz-Hodge 3D Winding Potential Solver, Topological Defect Atlas & Automatic VC3D Constraint Generator for Vesuvius Challenge Scroll Unwrapping**

`vesuvius-windsync` integrates sparse, local single-ray crossing probes exported by [`WindingInferenceStore`](https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/winding_supervision.py) into a global 3D continuous winding scalar field $W(z, y, x)$, without GPUs and without human labels as solver inputs. Because raw shards only encode supervision along single rays (matching `1.78%–4.43%` of arbitrary cross-ray human point pairs within `r <= 8..12` voxels at `MAE = 0.147–0.159`), continuous 3D integration enables predicting relative winding across arbitrary separate rays anywhere inside the solved bounding box (**`99.76%` domain coverage**, `16,230 / 16,269` human pairs on **PHercParis4** `Scroll 1`, including harmonically infilled regions) in **197.5s** (`--num-threads 32`, `5.73 GiB` peak RSS on CPU) with **`96.48%` within ±1 wrap (`MAE = 0.427`, `r = 0.99854`, `slope = 1.0208`)**, reaches **`MAE = 0.402` (`r = 0.99944`, `59/59`, after fitting a single global constant offset `121.63`)** on `abs_winding.json`, and computes an unsupervised interval-residual defect atlas whose quartiles order relative-pair MAE monotonically from **`0.362` (Q1)** to **`0.524` (Q4)**.

Directly targets the [Vesuvius Challenge Open Problem on Winding Annotations](https://scrollprize.org/open_problems) and integrates with [`ScrollPrize/villa/spiral-fitting/winding_supervision.py`](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) and VC3D `PointCollections`.

---

## Why Local Ray Crossings Need Global 3D Field Integration

Upstream [`WindingInferenceStore`](https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/winding_supervision.py) stores crossing levels along short neural ray probes (`crossing_t`, `crossing_level`, `INWARD_RAY_TREND = -0.5`). Two bottlenecks limit dense whole-scroll coverage from raw shards alone:

1. **Spatial locality of single-ray pairs:** Crossings only yield relative targets along the **same** ray. Across all `16,269` human `relative_windings.json` point pairs on PHercParis4, matching points to a shared ray via `vesuvius-windsync`'s own same-ray baseline within `r <= 8` (`r <= 12`) voxels covers only **`290` (`1.78%`)** to **`720` (`4.43%`)** pairs—leaving `95.6%–98.2%` of pairs unsupervised across separate rays. (On the short-span same-ray subset it does cover, same-ray discrete matching remains accurate with `MAE = 0.147–0.159`.)
2. **Discrete lateral crossing clustering:** Naively clustering discrete crossing indices laterally across rays trades off graph fragmentation at tight radii against cross-wrap aliasing across sheet thickness at wider radii.

**Core mathematical observation:** While the winding coordinate $W(z, y, x)$ wraps every sheet thickness, its **spatial gradient** $\mathbf{g} = \nabla W$ is smooth across wraps. Recovering $W$ from $\mathbf{g}$ by global vector-field integration avoids discrete cross-wrap aliasing.

---

## Method (3 Stages, Zero GPUs, Zero Human Labels as Solver Inputs)

### Stage 1 — Length-Weighted Helmholtz-Hodge 3D Poisson Potential
Every adjacent ray crossing pair $(x_{r,k}, x_{r,k+1})$ with physical spacing $d_k = \|x_{r,k+1} - x_{r,k}\|$ and canonical outward ray direction $\mathbf{u}_r$ gives a directional gradient probe. Naive voxel averaging $\frac{1}{n}\sum \mathbf{u}_k / d_k$ exhibits an upward over-counting bias (`RW slope = 1.0746` on PHercParis4 at `H=64`) due to Jensen's inequality ($\mathbb{E}[1/d_k] > 1/\mathbb{E}[d_k]$). `vesuvius-windsync` reduces this bias (`RW slope 1.0746 -> 1.0251` at `H=64`) via a **length-weighted voxel gradient estimator**:

$$\mathbf{g}_v = \frac{\sum_{k \in v} \mathbf{u}_k}{\sum_{k \in v} d_k}$$

Subtracting the analytical umbilicus branch-cut circulation $s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}$ removes the spiral cut ($s_\theta = +1$ for CW outward scrolls, $-1$ for CCW, $0$ for branch-cut-free, or `auto`), and preconditioned Conjugate Gradient solves one strictly SPD full-grid weighted Poisson system (`H = 64` voxels) with light harmonic hole infill (`eps_fill = 0.05`):

$$\nabla \cdot \left(w \nabla \tilde{W}\right) = \nabla \cdot \left(w \left(\mathbf{g} - s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}\right)\right)$$

Stage 1 also computes the coarse 3D discrete plaquette circulation `curl_defect` ($|\nabla \times \tilde{\mathbf{g}}| \cdot H^2$, wraps around an $H \times H$ coarse cell) on occupied plaquettes of the branch-cut-subtracted coarse gradient field $\tilde{\mathbf{g}} = \mathbf{g} - s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}$, which is carried into the final `winding_field.npz`.

### Stage 2 — Coarse-to-Fine Exact Trilinear Huber Refinement (`H = 64 -> 32 -> 24`)
Stage 1 still shows residual slope offset (`1.0251`) and coarse-grid discretization error (`H=64`). Warm-starting from Stage 1, Stage 2 reduces slope (`1.0251 -> 1.0208`) and cuts `RW MAE` (`0.587 -> 0.427`) by directly optimizing continuous trilinear field differences on `5,977,667` adjacent (`k=1`) and multi-step (`k=2..24`) exact ray-crossing pairs filtered for Stage-1 consistency, using scale-balanced Huber loss ($\delta = 0.35$ wraps) plus **second-order finite-difference curvature smoothing** (zero penalty on linear winding gradients):

$$\min_{\tilde{W}} \sum_{(p_1, p_2, \Delta w)} \frac{1}{\sqrt{|\Delta w|}} \mathcal{H}_{0.35}\!\left(\tilde{W}(p_2) - \tilde{W}(p_1) + s_\theta \frac{\Delta \theta}{2\pi} - \Delta w\right) + \lambda \|\Delta_{\text{2nd}} \tilde{W}\|_2^2$$

### Stage 3 — Unsupervised Interval-Residual Atlas, Drop-In Store Purification & VC3D Export
Evaluating the Stage-2 refined field $W(z, y, x)$ across all raw crossing intervals produces:
1. **Unsupervised Interval-Residual Atlas (paired with Stage-1 Curl Atlas):** Computes per-voxel RMS interval residual $e_{\text{rms}}(v)$ (`residual_defect`) across raw crossing intervals and stores it in `winding_field.npz` alongside the Stage-1 coarse `curl_defect` ($|\nabla \times \tilde{\mathbf{g}}| \cdot H^2$; the benchmark quartile table below stratifies by `residual_defect`).
2. **Purified `WindingInferenceStore` (`format_version=1`):** Re-orients globally inverted rays (`1,375` rays on PHercParis4) and splits rays across post-reorientation high-residual intervals (`> 0.65` wraps; `46,011` intervals split), exported with canonical SHA256 manifests verified by upstream `WindingInferenceStore(..., verify=True)`. Note: purification does not measurably alter short-range same-ray exact accuracy (`85.97%` over `720` raw pairs vs `85.73%` over `729` purified pairs at `r <= 12`).
3. **VC3D `PointCollections`:** Automatically exports schema-compatible `windsync_same_windings.json` and `windsync_relative_windings.json` sampled from low-defect (`<= Q50`) scroll regions, targeting integer level sets within `±0.20` wraps (`same_windings`) and `±0.22` wraps (`relative_windings`) of the solved field (arbitrary additive constant offset relative to `abs_winding.json`).

---

## Evaluation on Public PHercParis4 (Scroll 1, All 7 Shards)

Human annotations (`relative_windings.json`, `abs_winding.json`, `same_windings.json`, `verified_patches_100226`) are never used as solver inputs. Standalone solver hyperparameters and chirality (`--spiral-sense cw`, $s_\theta = +1$) were developed using public `relative_windings.json` and `abs_winding.json` (Section 3 below), whereas `same_windings.json`, `eval_fibers`, and `verified_patches_100226` were not tuned against.

### 1. Whole-Scroll Winding Accuracy & Coverage

| Method | `relative_windings` Coverage (of 16,269) | RW Exact Round Acc | RW Within ±1 Wrap | RW MAE (wraps) | RW Med AE | RW Pearson $r$ | RW Slope | `abs_winding` MAE* / $r$ (59/59) | `same_windings` Med Dev / `< 1.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw Store Same-Ray Discrete (`r <= 8`) | `290` (`1.78%`) | `84.48%` | `99.66%` | `0.159` | — | `0.9432` | — | N/A (local) | N/A (local) |
| Raw Store Same-Ray Discrete (`r <= 12`) | `720` (`4.43%`) | `85.97%` | `99.44%` | `0.147` | — | `0.9328` | — | N/A (local) | N/A (local) |
| Raw Store Same-Ray Sub-Voxel (`r <= 12`) | `720` (`4.43%`) | `91.53%` | `99.31%` | `0.218` | — | `0.9519` | — | N/A (local) | N/A (local) |
| **Stage 1 Length-Weighted Poisson (`H=64`)** | **`16,230` (`99.76%`)** | `57.40%` | `92.53%` | `0.587` | `0.421` | `0.99757` | `1.0251` | `0.573` / `0.99905` | `0.261` / `91.5%` |
| **Stage 2 Huber Field (`H=24`, CW)** | **`16,230` (`99.76%`)** | **`72.00%`** | **`96.48%`** | **`0.427`** | **`0.276`** | **`0.99854`** | **`1.0208`** | **`0.402`** / **`0.99944`** | **`0.211`** / **`95.4%`** |

\*`99.76%` is bounding-box domain coverage (`16,230 / 16,269` human pairs falling inside the solved field grid bounds, including harmonically infilled regions). `abs_winding` (`gt_min = 10`, `gt_max = 63` wraps; `results/phercparis4_eval.json`) is evaluated after fitting one global additive constant shift (`global_offset = 121.63` wraps) because PDE integration solves winding potential up to an additive constant. `same_windings` evaluates all `125 / 125` covered multi-point collections (`4,923 / 5,413` points). Reproducible Stage-1 estimator and chirality ablations live in `scripts/run_ablations.py` and `results/phercparis4_ablations.json`.

### 2. Accuracy vs Span Distance (`relative_windings` by $|\Delta w|$)

| Separation $|\Delta w|$ | Pairs | Stage 2 Exact Acc | Stage 2 Within ±1 | Stage 2 MAE | Stage 2 Med AE |
| --- | --- | --- | --- | --- | --- |
| `1–2` wraps | `3,566` | `88.64%` | `99.44%` | `0.251` | `0.187` |
| `3–5` wraps | `3,663` | `79.14%` | `97.79%` | `0.353` | `0.228` |
| `6–15` wraps | `5,409` | `71.07%` | `95.97%` | `0.447` | `0.296` |
| `> 15` wraps (very long range) | `3,592` | `49.58%` | `92.96%` | `0.648` | `0.506` |

### 3. Unsupervised Interval-Residual Defect Stratification & Chirality Sensitivity

Of the `16,230` covered pairs, **`15,828` pairs** have finite `residual_defect` values (`402` pairs outside the valid interval-residual mask are excluded). Stratifying those `15,828` pairs by unsupervised Stage-3 `residual_defect` quartile shows monotonic ordering across Q1–Q4 in MAE (`0.362 -> 0.524`), Med AE (`0.211 -> 0.361`), and exact accuracy (`78.22% -> 63.43%`):

| Residual-RMS Quartile | Pairs | Interval RMS Range | Exact Acc | Within ±1 | MAE | Med AE |
| --- | --- | --- | --- | --- | --- | --- |
| **Q1 (Lowest residual)** | `3,957` | `0.043–0.114` | **`78.22%`** | `97.52%` | **`0.362`** | **`0.211`** |
| **Q2** | `3,939` | `0.114–0.139` | `75.88%` | `98.25%` | `0.370` | `0.262` |
| **Q3** | `3,956` | `0.139–0.166` | `72.60%` | `97.04%` | `0.416` | `0.286` |
| **Q4 (Highest residual)** | `3,976` | `0.166–1.033` | `63.43%` | `94.19%` | `0.524` | `0.361` |

Chirality sensitivity (`s_theta` in `{-1, 0, +1}`): `relative_windings` and `same_windings` metrics stay within `~0.01` wraps across choices, while matching PHercParis4's CW outward sense ($s_\theta = +1$) reduces Stage-1 `abs_winding` MAE (`0.842 (CCW) -> 0.702 (none) -> 0.573 (CW)`) and yields Stage-2 `abs_winding` `MAE = 0.402` (`r = 0.99944`).

On `644 / 645` auto-traced fibers in `eval_fibers/` (scaled `0.25x` from `2.4 um` level-0 to `9.6 um`), median local drift along fibers is **`0.329` wraps per `1,000` voxels** (`h_median_within_std = 1.244`, `v_median_within_std = 1.010`).

### 4. Compute Footprint & Upstream Drop-In Parity
- **Hardware & Runtime (7 shards, `22.71M` crossings):** `197.54s` solve (`Stage 1: 57.88s`, `Stage 2: 116.64s`, `Stage 3: 15.20s`; `4:04.15` total CLI including 7-shard SHA256 serialization, VC3D export, evaluation JSON, and 300-DPI PNGs) using dual-socket Intel Xeon 6767P (128 cores / 256 threads, run with `--num-threads 32`, zero GPU).
- **Peak Memory (RSS):** `5.73 GiB` (`6,005,172 KB`).
- **Purified Store Parity & VC3D Export:** Exported 7-shard store (`1,154,131` rays, `22,667,053` crossings; `1,375` rays re-oriented; `46,011` intervals split) passed upstream `WindingInferenceStore(..., verify=True)` and sampled `sample_adjacent(1024)` / `sample_relative(1024, 1, 10)` returning `(1024, 2, 3)` finite `"points"` and `(1024,)` finite `"target"` tensors; exported `same_windings` (azimuthally ordered constant-`(z, w)` arcs) and `relative_windings` VC3D collections (`vc_pointcollections_json_version == "1"`, `uint64` IDs, `from_json` fields verified against upstream `ScrollPrize/villa/volume-cartographer/core/src/PointCollections.cpp::loadFromJSON`, and `residual_defect <= Q50` checked by `scripts/verify_upstream_parity.py`; not compiled/loaded in the C++ VC3D GUI binary).

### 5. Controlled Downstream `ScrollPrize/villa/spiral-fitting` Multi-Seed A/B (`PHercParis4`)
**Raw Inference** and **Purified Store** run **100% unmodified** [`ScrollPrize/villa/spiral-fitting/fit_spiral.py`](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) at pinned commit `0c304346` (`z=[8500, 17000)`, `4,000` training steps, `3` paired seeds `0, 1, 2`, AMD Instinct MI250X, **`0` NaN/non-finite gradient steps across all 9 runs**); the **WindSync 3D Field** arm runs on top of the purified store and injects an additional continuous 3D winding-difference supervision loss via the zero-patch runtime wrapper `scripts/run_fit_with_windsync.py` (`WindingFieldSupervision`). All human supervision (`input_use_verified_patches=false`, `input_use_fibers=false`, `input_use_tracks=false`, `input_use_pcl_*=false`) and gradient-magnitude supervision (`input_use_gradient_magnitude=false`) were disabled, and checkpoints were evaluated against **all 5 held-out human/automatic benchmarks** via `scripts/eval_spiral_checkpoint.py` (`results/phercparis4_downstream_ab.json`). Uncertainty `±` denotes population standard deviation (`ddof=0`) across the 3 seeds:

| Arm (3 Seeds: `0, 1, 2`) | Opt Time | RW MAE ↓ (14.7k pairs) | RW Exact (`±0.5`) ↑ | RW Within ±1 ↑ | RW `>15` Wrap MAE ↓ | `abs_winding` MAE ↓ (51 pts) | Same-Wind Med `|ΔW|` ↓ (73.7k pairs) | Same `≤0.5` ↑ | Fiber Drift `/1k vx` ↓ (618 fibers) | `verified_patches_100226` Strict Area ↑ (361 ROI patches) | `verified_patches_100226` Splicing Area ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Raw Inference** (`fit_spiral.py`) | `35.3m` | `1.200 ± 0.005` | `41.98%` | `72.73%` | `2.580` | `0.545 ± 0.018` | `1.432` | `26.39%` | `1.340` | `12.15%` (`1.7` patches) | `18.29%` (`21.3` patches) |
| **Purified Store** (`fit_spiral.py`) | `34.8m` | `1.201 ± 0.010` | `41.98%` | `72.65%` | `2.584` | `0.557 ± 0.023` | `1.412` | `27.19%` | `1.323` | `12.01%` (`1.7` patches) | `18.15%` (`20.7` patches) |
| **WindSync 3D Field** (`WindingFieldSupervision` + Purified) | `39.7m` (`+12.5%`) | **`0.774 ± 0.003`** (**`-35.5%`**) | **`57.19%`** (**`+15.2 pp`**) | **`87.95%`** (**`+15.2 pp`**) | **`1.507`** (**`-41.6%`**) | `0.518 ± 0.007` (within noise) | **`0.380`** (**`-73.5%`**, `3.77×`) | **`58.81%`** (**`2.23×`**) | **`0.827`** (**`-38.3%`**) | **`25.04%`** (`7.3` patches, **`2.06×`**) | **`37.34%`** (`50.7` patches, **`2.04×`**) |

Stage-3 purification alone leaves downstream `fit_spiral.py` essentially unchanged vs Raw (`RW MAE` `1.201 vs 1.200` within seed spread; flat/slightly lower on `RW Within ±1` `72.65% vs 72.73%`, strict area `12.01% vs 12.15%`, and splicing area `18.15% vs 18.29%`; small within-noise shifts on `same_windings` median `-1.4%` and `eval_fibers` drift `-1.23%`, paired `Δ = -0.016 ± 0.021`). Hypothesized mechanism (not isolated by an ablation): upstream `fit_spiral.py` applies Huber loss (`delta = 0.5`) only along single 1D rays, so re-orienting the `0.12%` globally inverted rays (`1,375`) may not supply cross-ray phase constraints. Injecting continuous 3D cross-ray and cross-Z winding-difference supervision from `winding_field.npz` via `vesuvius_windsync.torch_supervision.WindingFieldSupervision` (`scripts/run_fit_with_windsync.py`, sampling `24k` near-Z + `24k` global 3D low-defect pairs per step with exact shell-boundary masking) yields **4 clear improvements** (`relative_windings`, `same_windings`, `eval_fibers`, `verified_patches_100226`) **plus 1 shift within seed noise** (`abs_winding`: `0.545 ± 0.018 -> 0.518 ± 0.007`, paired `Δ = -0.027 ± 0.020` across 3 seeds / 51 points; `same_windings`, `eval_fibers`, and `verified_patches_100226` are un-tuned).
- **Strict area** (upstream `satisfaction_metrics.py`): fraction of total ROI patch area whose valid quads satisfy `spiral_residual <= 0.45 * dr_per_winding` and `scan_residual <= 6.0` voxels (patch satisfied at `>=95%` ROI quads).
- **Splicing area**: same area-weighted fraction under relaxed splicing thresholds (`spiral_residual <= 0.495 * dr_per_winding`, `scan_residual <= 12.0` voxels; patch satisfied at `>=90%` ROI quads).

### 6. Untouched `verified_patches_100226` Evaluation & 13-Config Sensitivity Audit
- **Untouched Human Verified Patches (`scripts/eval_verified_patches.py`, `results/phercparis4_verified_patches_eval.json`):** Evaluating on an evenly indexed `500`-patch draw across sorted patch directories (`np.linspace`) yields **`426` patches** with `>=10` finite vertices inside solved `winding_field.npz` Z bounds (`985,074` vertices evaluated, **`83.55%` mean domain coverage**; distinct from the `361` valid-quad patches / `751,952` quad centers inside the downstream `z=[8500, 17000)` ROI), giving median within-patch unwrapped `std = 0.349` wraps, **`78.4%` mean per-patch vertex agreement within `0.50` wraps** (`patch_within_0p50_mean_frac`: mean across evaluated patches of the per-patch fraction of finite-field vertices with `|w_unwrapped - median_w| <= 0.50` wraps; `50.5%` of patches with `std <= 0.35`), and **`47.6%` pooled vertex agreement within `0.50` wraps** (`vertex_within_0p50_frac` across all `985,074` vertices, pulled down by large low-agreement bands such as `0000_low_band_final` with `193,297` vertices at `5.4%`) alongside `83.55%` mean domain coverage. Across raw shards vs Stage-3 purified shards, inter-ray sign-flip observations move from **`12 / 36,212`** (`3.31` per `10k` multi-ray patch-pair obs) to **`8 / 36,137`** (`2.21` per `10k` obs; small counts, directional only).
- **Hyperparameter Sensitivity (`scripts/run_sensitivity.py`, `results/phercparis4_sensitivity.json`):** Varying `refine_reg_weights` (`0.5×`/`2.0×`), `huber_delta` (`0.5×`/`2.0×`), `refine_lrs` (`0.5×`/`2.0×`), `coarse_spacing` (`48`/`64`/`80`), `refine_spacings` (`16`/`24`/`32`), and `interval_residual_threshold` (`0.50`/`0.65`/`0.80`) across **`13`** configurations holds `RW MAE` inside **`0.4219–0.4370`** (`0.4271` default) and `RW Exact` inside **`71.06%–72.46%`** (`72.00%` default).

---

## Visual Results

| Whole-Scroll Winding Field & Defect Atlas | Quantitative Benchmarks |
| :---: | :---: |
| ![Winding Field Slices](assets/phercparis4_winding_field_slices.png) | ![Benchmarks](assets/phercparis4_benchmarks.png) |

| Downstream `fit_spiral.py` 3-Seed A/B (`4,000` Steps) | Sensitivity Sweep & Untouched Verified Patches |
| :---: | :---: |
| ![Downstream Multi-Seed A/B](assets/downstream_ab_comparison.png) | ![Verified Patches and Sensitivity](assets/verified_patches_and_sensitivity.png) |

![Same-Windings Consistency and Interval Residuals](assets/phercparis4_same_windings_consistency.png)

---

## Quick Start & Drop-In Integration

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -v
```

### Reproduce PHercParis4 Results

```bash
# 1. Download public PHercParis4 winding_inference shards & annotations (SHA256-verified shard arrays)
python scripts/download_phercparis4.py --out ./data/PHercParis4

# 2. Solve whole-scroll 3D winding field, purify shards, export VC3D constraints, & run eval
windsync solve \
  --winding-dir ./data/PHercParis4/winding_inference \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --out-dir ./outputs/phercparis4 \
  --spiral-sense cw \
  --eval-data-dir ./data/PHercParis4 \
  --visualize \
  --num-threads 32
```

### Query Any 3D Point & Load Purified Shards in `ScrollPrize/villa`

```python
import numpy as np
from vesuvius_windsync import WindingField, load_umbilicus

umb = load_umbilicus("./data/PHercParis4/umbilicus.json")
field = WindingField.load("./outputs/phercparis4/winding_field.npz")

pts_zyx = np.array([[11000.0, 3200.0, 4100.0], [11000.0, 3450.0, 4300.0]])
w_tot, w_tilde, theta = field.evaluate(pts_zyx, umb)
res_rms, curl_mag = field.evaluate_defect(pts_zyx)
dw_pair = field.predict_relative(pts_zyx[:1], pts_zyx[1:], umb)
```

In `ScrollPrize/villa/spiral-fitting`, point `--winding-inference-dir` directly at `./outputs/phercparis4/purified_winding_inference`, or supervise an unmodified `fit_spiral.py` run with continuous 3D pairs from `winding_field.npz` using `vesuvius_windsync.torch_supervision.WindingFieldSupervision` / `scripts/run_fit_with_windsync.py`:

```bash
python scripts/run_fit_with_windsync.py \
  --windsync-field ./outputs/phercparis4/winding_field.npz \
  --windsync-umbilicus ./data/PHercParis4/umbilicus.json \
  --spiral-fitting-dir /path/to/villa/spiral-fitting \
  --inputs ./configs/inputs_purified.json \
  --object-store ./data/phercparis4_base.vcobj \
  --cache ./cache
```

Or use `WindingInferenceStore` / `WindingFieldSupervision` directly in Python:

```python
from winding_supervision import WindingInferenceStore
from vesuvius_windsync.torch_supervision import WindingFieldSupervision

store = WindingInferenceStore(
    "./outputs/phercparis4/purified_winding_inference",
    device="cpu",
    verify=True,
    z_to_umbilicus_yx=umb,
)
sup = WindingFieldSupervision("./outputs/phercparis4/winding_field.npz", "./data/PHercParis4/umbilicus.json", device="cuda")
```

---

## License

MIT License (`LICENSE`).
