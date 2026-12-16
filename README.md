# vesuvius-windsync

**Length-Weighted Helmholtz-Hodge 3D Winding Potential Solver, Topological Defect Atlas & Automatic VC3D Constraint Generator for Vesuvius Challenge Scroll Unwrapping**

`vesuvius-windsync` integrates sparse, local single-ray crossing probes exported by [`WindingInferenceStore`](https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/winding_supervision.py) into a global 3D continuous winding scalar field $W(z, y, x)$, without GPUs and without human labels as solver inputs.

- **Global 3D Field Integration & Auto-Chirality (`PHercParis4`, `--spiral-sense auto` -> `s_theta = -1.0`, CPU `213.2s`):** Turns single-ray probes (covering `1.78%–4.43%` of cross-ray human point pairs within `r <= 8..12` voxels) into dense **`99.76%` bounding-box domain coverage** (`16,230 / 16,269` human `relative_windings.json` pairs, **`73.07%` exact**, **`96.25%` within ±1 wrap**, **`MAE = 0.420`**, `r = 0.99858`), cuts pooled `985,074`-vertex `verified_patches_100226` MAE by **`-69.3%`** vs `s_theta = +1` (`1.653 -> 0.507` wraps, `+13.8 pp` within `0.50` from `47.61%` to `61.40%`, driven mainly by fixing the `2`-wrap/turn artifact on `193,297`-vertex multi-turn sheet `0000_low_band_final` [`19.6%` of vertices], alongside patch-level median std `0.349 -> 0.338` and mean patch within-0.50 `78.44% -> 79.24%`), lowers `same_windings` median deviation to **`0.200`** (`95.8% < 1.0`), reaches **`0.287 /1k`** fiber drift, and orders relative-pair MAE monotonically from **`0.358` (Q1)** to **`0.517` (Q4)** via the unsupervised interval-residual atlas.
- **Unified Downstream `fit_spiral.py` Benchmark (`PHercParis4`, 5 Arms × 3 Seeds):** Adding continuous 3D field supervision (`fibers_plus_windsync`) outperforms `fibers_plus_raw` by **`-41.8%`** on `relative_windings` MAE (`1.201 -> 0.699`), **`-62.4%`** on `same_windings` median deviation (`0.988 -> 0.371`), **`-42.0%`** on fiber drift (`1.020 -> 0.592 /1k`), **`-35.2%`** on `abs_winding` MAE (`0.594 -> 0.385`), and **`+76.0%`** on strict `verified_patches_100226` satisfied area (`16.19% -> 28.49%`; **`+224.4%` / `3.24×`** vs `fibers_only` at `8.78%`). **`windsync_field` alone** (no fibers) beats `fibers_plus_raw` on every evaluated metric (**`-36.0%`** RW MAE, **`-64.4%`** same-sheet, **`-20.9%`** fiber drift, **`+73.4%`** strict area `28.08%` vs `16.19%`).
- **Unseen Second Public Scroll Generalization (`PHerc0332`, `ACW`, `--spiral-sense auto` -> `s_theta = +1.0`):** On `PHerc0332` (`z=[1800, 4500)`), `auto` selects `s_theta = +1.0` (`c_harm = +0.687`, `31.8s` solve — matching ScrollPrize's horizontal `x -> -x` flip in `ACW` transforms), lifting pure winding-only `fit_spiral.py` slice-line accuracy **`3.89×`** (`f05_cens 11.13% -> 43.25%`), slice coverage `54.31% -> 99.36%`, and cutting sheet jumps `-53.2%`; added to a **multi-source `wc21` baseline** (`79,971` evaluated ROI patches + `181,462` fibers + `209` seam-anchor PCLs, `input_use_tracks=false`), WindSync cuts slice sheet jumps **`-11.7%`** (`0.733 -> 0.647 /1k`) while improving slice accuracy, held-out anchor off-rate (`30.54% -> 30.14%`), and training patch satisfaction (`17.84% -> 18.28%`, area-weighted `12.94% -> 13.43%`).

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
Every adjacent ray crossing pair $(x_{r,k}, x_{r,k+1})$ with physical spacing $d_k = \|x_{r,k+1} - x_{r,k}\|$ and canonical outward ray direction $\mathbf{u}_r$ gives a directional gradient probe. Naive voxel averaging $\frac{1}{n}\sum \mathbf{u}_k / d_k$ exhibits an upward over-counting bias (`RW slope = 1.0746` on PHercParis4 at `H=64`) due to Jensen's inequality ($\mathbb{E}[1/d_k] > 1/\mathbb{E}[d_k]$). `vesuvius-windsync` reduces this bias (`RW slope 1.0746 -> 1.0251` in `v1` at `s_theta = +1.0`, and `1.0252` in `v2` at `auto -> -1.0`; `results/phercparis4_ablations.json`, `results/phercparis4_eval.json`) via a **length-weighted voxel gradient estimator**:

$$\mathbf{g}_v = \frac{\sum_{k \in v} \mathbf{u}_k}{\sum_{k \in v} d_k}$$

Subtracting the analytical umbilicus branch-cut circulation $s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}$ removes the spiral cut: in image `(z, y, x)` coordinates ($\theta = \operatorname{atan2}(\Delta y, \Delta x)$), upstream `ScrollPrize/villa` defines shifted winding $W = r/dr - \theta_{\text{spiral}}/(2\pi)$, giving **`s_theta = -1` for CW outward scrolls** (`dr/dtheta > 0`, e.g. `PHercParis4`) and **`s_theta = +1` for ACW/CCW outward scrolls** (`transforms.py` horizontally reflects `x_spiral = -x` so $\theta_{\text{spiral}} = \pi - \theta$, e.g. `PHerc0332`), `0` for branch-cut-free, or the default `auto` which estimates harmonic loop circulation $c_{\text{harm}}$ directly from ray crossings (falling back to a `2*H` probe grid if coarse annulus gaps appear; auto-detecting **`c_harm = -0.568` -> `s_theta = -1.0`** on `PHercParis4` CW and **`c_harm = +0.687` -> `s_theta = +1.0`** on `PHerc0332` ACW). Preconditioned Conjugate Gradient then solves one strictly SPD full-grid weighted Poisson system (`H = 64` voxels) with light harmonic hole infill (`eps_fill = 0.05`):

$$\nabla \cdot \left(w \nabla \tilde{W}\right) = \nabla \cdot \left(w \left(\mathbf{g} - s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}\right)\right)$$

Stage 1 also computes the coarse 3D discrete plaquette circulation `curl_defect` ($|\nabla \times \tilde{\mathbf{g}}| \cdot H^2$, wraps around an $H \times H$ coarse cell) on occupied plaquettes of the branch-cut-subtracted coarse gradient field $\tilde{\mathbf{g}} = \mathbf{g} - s_\theta \frac{\nabla \theta_{\text{umb}}}{2\pi}$, which is carried into the final `winding_field.npz`.

### Stage 2 — Coarse-to-Fine Exact Trilinear Huber Refinement (`H = 64 -> 32 -> 24`)
Stage 1 still shows residual slope offset (`1.0252`) and coarse-grid discretization error (`H=64`). Warm-starting from Stage 1, Stage 2 reduces slope (`1.0252 -> 1.0214`) and cuts `RW MAE` (`0.587 -> 0.420`) by directly optimizing continuous trilinear field differences on `5,977,734` adjacent (`k=1`) and multi-step (`k=2..24`) exact ray-crossing pairs filtered for Stage-1 consistency, using scale-balanced Huber loss ($\delta = 0.35$ wraps) plus **second-order finite-difference curvature smoothing** (zero penalty on linear winding gradients):

$$\min_{\tilde{W}} \sum_{(p_1, p_2, \Delta w)} \frac{1}{\sqrt{\max(|\Delta w|, 1)}} \mathcal{H}_{0.35}\!\left(\tilde{W}(p_2) - \tilde{W}(p_1) + s_\theta \frac{\Delta \theta}{2\pi} - \Delta w\right) + \lambda \|\Delta_{\text{2nd}} \tilde{W}\|_2^2$$

### Stage 3 — Unsupervised Interval-Residual Atlas, Drop-In Store Purification & VC3D Export
Evaluating the Stage-2 refined field $W(z, y, x)$ across all raw crossing intervals produces:
1. **Unsupervised Interval-Residual Atlas (paired with Stage-1 Curl Atlas):** Computes per-voxel RMS interval residual $e_{\text{rms}}(v)$ (`residual_defect`) across raw crossing intervals and stores it in `winding_field.npz` alongside the Stage-1 coarse `curl_defect` ($|\nabla \times \tilde{\mathbf{g}}| \cdot H^2$; the benchmark quartile table below stratifies by `residual_defect`).
2. **Purified `WindingInferenceStore` (`format_version=1`):** Re-orients globally inverted rays (`1,380` rays on PHercParis4) and splits rays across post-reorientation high-residual intervals (`> 0.65` wraps; `45,651` intervals split), exported with canonical SHA256 manifests verified by upstream `WindingInferenceStore(..., verify=True)`. Note: purification does not measurably alter short-range same-ray exact accuracy (`85.97%` over `720` raw pairs vs `85.73%` over `729` purified pairs at `r <= 12`).
3. **VC3D `PointCollections`:** Automatically exports schema-compatible `windsync_same_windings.json` and `windsync_relative_windings.json` sampled from low-defect (`<= Q50`) scroll regions, targeting integer level sets within `±0.18` wraps (`0.22` fallback on small synthetic domains) for `same_windings` and `±0.22` wraps for `relative_windings` of the solved field (arbitrary additive constant offset relative to `abs_winding.json`).

---

## Evaluation on Public PHercParis4 (Scroll 1, All 7 Shards)

Human annotations (`relative_windings.json`, `abs_winding.json`, `same_windings.json`, `verified_patches_100226`) are never used as solver inputs. Default solver hyperparameters come from the `v1` `PHercParis4` sensitivity study (`results/phercparis4_sensitivity.json`, run on `relative_windings.json` at `s_theta = +1.0`) and were reused unchanged across all `v2` runs; chirality (`s_theta = -1.0`, `c_harm = -0.5681`) is selected directly from raw rays via `--spiral-sense auto` (`same_windings.json`, `eval_fibers`, and the `985,074`-vertex `verified_patches_100226` evaluation were never used to tune hyperparameters).

### 1. Whole-Scroll Winding Accuracy & Coverage

| Method | `relative_windings` Coverage (of 16,269) | RW Exact Round Acc | RW Within ±1 Wrap | RW MAE (wraps) | RW Med AE | RW Pearson $r$ | RW Slope | `abs_winding` MAE* / $r$ (59/59) | `same_windings` Med Dev / `< 1.0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw Store Same-Ray Discrete (`r <= 8`) | `290` (`1.78%`) | `84.48%` | `99.66%` | `0.159` | — | `0.9432` | — | N/A (local) | N/A (local) |
| Raw Store Same-Ray Discrete (`r <= 12`) | `720` (`4.43%`) | `85.97%` | `99.44%` | `0.147` | — | `0.9328` | — | N/A (local) | N/A (local) |
| Raw Store Same-Ray Sub-Voxel (`r <= 12`) | `720` (`4.43%`) | `91.53%` | `99.31%` | `0.218` | — | `0.9519` | — | N/A (local) | N/A (local) |
| **Stage 1 Length-Weighted Poisson (`H=64`, `auto -> -1.0`)** | **`16,230` (`99.76%`)** | `57.57%` | `92.32%` | `0.587` | `0.416` | `0.99755` | `1.0252` | `0.842` / `0.99742` | `0.262` / `91.5%` |
| **Stage 2 Huber Field (`H=24`, `auto -> -1.0`)** | **`16,230` (`99.76%`)** | **`73.07%`** | **`96.25%`** | **`0.420`** | **`0.272`** | **`0.99858`** | **`1.0214`** | `0.674` / `0.99776` | **`0.200`** / **`95.8%`** |

\*`99.76%` is bounding-box domain coverage (`16,230 / 16,269` human pairs falling inside the solved field grid bounds, including harmonically infilled regions). `abs_winding` (`gt_min = 10`, `gt_max = 63` wraps; `results/phercparis4_eval.json`) is evaluated after fitting one global additive constant shift (`global_offset = 122.58` wraps) because PDE integration solves winding potential up to an additive constant (standalone `s_theta = -1.0` gives `0.674` on those `59` points vs `0.402` at `s_theta = +1.0` while cutting pooled vertex MAE across `985,074` human patch vertices by `-69.3%`, and downstream `fibers_plus_windsync` reaches `0.385`). `same_windings` evaluates all `125 / 125` covered multi-point collections (`4,923 / 5,413` points). Reproducible Stage-1 estimator and `s_theta` ablations (`results/phercparis4_ablations.json`, recorded with sign-explicit keys `stage1_naive_s_pos1`, `stage1_lw_s_pos1`, `stage1_lw_s_0`, `stage1_lw_s_neg1`) show Jensen-bias slope correction at matched `s_theta = +1.0` (`1.0746` naive -> `1.0251` length-weighted; `1.0252` at `s_theta = -1.0`).

### 2. Accuracy vs Span Distance (`relative_windings` by $|\Delta w|$)

| Separation $|\Delta w|$ | Pairs | Stage 2 Exact Acc | Stage 2 Within ±1 | Stage 2 MAE | Stage 2 Med AE |
| --- | --- | --- | --- | --- | --- |
| `1–2` wraps | `3,566` | `88.61%` | `99.47%` | `0.250` | `0.185` |
| `3–5` wraps | `3,663` | `79.42%` | `97.82%` | `0.349` | `0.224` |
| `6–15` wraps | `5,409` | `73.04%` | `95.99%` | `0.435` | `0.283` |
| `> 15` wraps (very long range) | `3,592` | `51.20%` | `91.87%` | `0.639` | `0.487` |

### 3. Unsupervised Interval-Residual Defect Stratification & Chirality Sign Verification

Of the `16,230` covered pairs, **`15,828` pairs** have finite `residual_defect` values (`402` pairs outside the valid interval-residual mask are excluded). Stratifying those `15,828` pairs by unsupervised Stage-3 `residual_defect` quartile shows monotonic ordering across Q1–Q4 in MAE (`0.358 -> 0.517`), Med AE (`0.210 -> 0.348`), and exact accuracy (`79.22% -> 64.40%`):

| Residual-RMS Quartile | Pairs | Interval RMS Range | Exact Acc | Within ±1 | MAE | Med AE |
| --- | --- | --- | --- | --- | --- | --- |
| **Q1 (Lowest residual)** | `3,950` | `0.043–0.112` | **`79.22%`** | `97.24%` | **`0.358`** | **`0.210`** |
| **Q2** | `3,945` | `0.112–0.137` | `76.96%` | `98.30%` | `0.362` | `0.261` |
| **Q3** | `3,958` | `0.137–0.165` | `73.83%` | `96.74%` | `0.407` | `0.279` |
| **Q4 (Highest residual)** | `3,975` | `0.165–0.978` | `64.40%` | `93.76%` | `0.517` | `0.348` |

Chirality sign verification: upstream `ScrollPrize/villa` (`sample_spiral.py`) defines $W = r/dr - \theta_{\text{spiral}}/(2\pi)$ while `transforms.py` horizontally flips $x_{\text{spiral}} = -x$ for `ACW` scrolls, giving CW $s_\theta = -1.0$ and ACW $s_\theta = +1.0$. Directly from raw ray circulation, `--spiral-sense auto` recovers **`c_harm = -0.568` -> `s_theta = -1.0`** on `PHercParis4` (CW) and **`c_harm = +0.687` -> `s_theta = +1.0`** on `PHerc0332` (ACW). Using `s_theta = -1.0` removes the `2`-wrap/turn artifact on large multi-turn sheet `0000_low_band_final` (`193,297` vertices; `span_95_05 = 22.72` wraps in `results/phercparis4_verified_patches_eval_s_pos1_v1.json`) and lowers `eval_fibers` median drift (`644 / 645` fibers) to **`0.287` wraps per `1,000` voxels** (`h_median_within_std = 1.022`, `v_median_within_std = 1.005`).

### 4. Compute Footprint & Upstream Drop-In Parity
- **Hardware & Runtime (7 shards, `22.71M` crossings):** `213.17s` auto-chirality CPU solve (`Stage 1: 86.92s`, `Stage 2: 103.35s`, `Stage 3: 15.88s`; `results/phercparis4_eval.json`) using `--num-threads 32`, zero GPU.
- **Purified Store Parity & VC3D Export:** Exported 7-shard store (`1,154,054` rays, `22,667,336` crossings; `1,380` rays re-oriented; `45,651` intervals split) passes upstream `WindingInferenceStore(..., verify=True)` and samples `(1024, 2, 3)` finite `"points"` / `(1024,)` finite `"target"` tensors; exported `same_windings` (azimuthally ordered constant-`(z, w)` arcs) and `relative_windings` VC3D collections (`vc_pointcollections_json_version == "1"`, `uint64` IDs, `from_json` fields verified against upstream `ScrollPrize/villa/volume-cartographer/core/src/PointCollections.cpp::loadFromJSON`, and `residual_defect <= Q50` checked by `scripts/verify_upstream_parity.py`; not compiled/loaded in the C++ VC3D GUI binary).

### 5. Controlled Downstream `ScrollPrize/villa/spiral-fitting` Multi-Seed A/B (`PHercParis4`, 5 Arms × 3 Seeds)
In the unified `v2` ablation cohort (`results/phercparis4_v2_ablations.json`, aggregated via `scripts/aggregate_v2_results.py`), **Fibers Only**, **Raw Winding Inference**, and **Fibers + Raw** run **100% unmodified** [`ScrollPrize/villa/spiral-fitting/fit_spiral.py`](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) (`z=[8500, 17000)`, `4,000` steps, `3` paired seeds `0, 1, 2`, AMD Instinct MI250X, **`0` NaN/non-finite steps across all 15 runs**). **WindSync Field** and **Fibers + WindSync** inject continuous 3D winding-difference supervision (`WindingFieldSupervision` via `scripts/run_fit_with_windsync.py`) on top of purified shards. All `fibers_*` arms load the `783,250` active ROI fibers decimated at upstream `40.0`-voxel spacing with `object_store_refresh_links=false`; human verified patches (`input_use_verified_patches=false`), tracks, point collections, and gradient-magnitude supervision (`input_use_gradient_magnitude=false`) are disabled. In our earlier `v1` baseline comparison (`results/phercparis4_downstream_ab.json`, `ddof=0`), Stage-3 ray purification alone without the continuous 3D field loss left `fit_spiral.py` essentially unchanged vs Raw (`RW MAE 1.201 vs 1.200`). Uncertainty `±` in the table below denotes sample standard deviation (`ddof=1`) across the 3 seeds:

| Arm (3 Seeds: `0, 1, 2`) | Opt Time | RW MAE ↓ (14.7k pairs) | RW Exact (`±0.5`) ↑ | RW Within ±1 ↑ | `abs_winding` MAE ↓ (51 pts) | Same-Wind Med `\|ΔW\|` ↓ (73.7k pairs) | Same `≤0.5` ↑ | Fiber Drift `/1k vx` ↓ (618 fibers) | `verified_patches_100226` Strict Area ↑ (361 ROI patches) | `verified_patches_100226` Splicing Area ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Fibers Only** (`fit_spiral.py`) | `24.7m` | `1.791 ± 0.033` | `27.85%` | `58.88%` | `1.552 ± 0.201` | `1.256 ± 0.024` | `26.87%` | `1.377 ± 0.011` | `8.78% ± 0.42%` (`0.0` patches) | `14.23%` (`2.0` patches) |
| **Raw Winding** (`fit_spiral.py`) | `37.4m` | `1.202 ± 0.007` | `41.85%` | `72.65%` | `0.545 ± 0.018` | `1.440 ± 0.032` | `26.20%` | `1.335 ± 0.011` | `12.10% ± 0.10%` (`2.0` patches) | `18.24%` (`21.3` patches) |
| **Fibers + Raw** (`fit_spiral.py`) | `54.5m` | `1.201 ± 0.019` | `40.74%` | `72.21%` | `0.594 ± 0.036` | `0.988 ± 0.063` | `32.63%` | `1.020 ± 0.024` | `16.19% ± 1.82%` (`1.7` patches) | `24.73%` (`18.3` patches) |
| **WindSync Field** (`WindingFieldSupervision`) | `45.3m` | **`0.769 ± 0.005`** (`-36.1%` vs Raw) | **`58.28%`** | `87.75%` | `0.534 ± 0.004` | **`0.351 ± 0.014`** (`-75.6%`) | **`61.18%`** | `0.807 ± 0.012` (`-39.6%`) | `28.08% ± 0.19%` (`5.3` patches, `2.32×`) | `42.11%` (`50.7` patches, `2.31×`) |
| **Fibers + WindSync** (`WindingFieldSupervision`) | `61.1m` | **`0.699 ± 0.027`** (**`-41.8%`** vs F+R) | `56.27%` | **`89.29%`** | **`0.385 ± 0.037`** (**`-35.2%`**) | `0.371 ± 0.006` (**`-62.4%`**) | `59.46%` | **`0.592 ± 0.016`** (**`-42.0%`**) | **`28.49% ± 1.39%`** (`1.3` patches, **`+76.0%`**, **`3.24×`** vs Fib) | **`42.16% ± 1.59%`** (`27.7` patches, **`+70.5%`**) |

- **Key paired findings (`results/phercparis4_v2_ablations.json`):** `windsync_field` without fibers beats `fibers_plus_raw` on every metric (`-36.0%` RW MAE, `-64.4%` same-sheet median, `-20.9%` fiber drift, `-12.7%` fiber jumps `7.59` vs `8.69 /1k`, `+73.4%` strict area `28.08%` vs `16.19%`). Adding fibers + WindSync reaches the best global accuracy across relative (`0.699`), absolute (`0.385 ± 0.037`, `71.90%` exact vs `52.29%` in `fibers_plus_raw`), fiber drift (`0.592 /1k`), and both verified-patch area metrics (`28.49%` strict, `42.16%` splicing). Note that because WindSync supplies smooth global sheet spacing while `fibers_only` aligns strongly to local patches of fibers, `windsync_field` achieves the highest discrete satisfied patch count (`5.3` strict [`>=95%` quads] / `50.7` splicing [`>=90%` quads] patches) while `fibers_plus_windsync` maximizes total satisfied area (`28.49%` / `42.16%`).
- **Strict area** (upstream `satisfaction_metrics.py`): fraction of total ROI patch area whose valid quads satisfy `spiral_residual <= 0.45 * dr_per_winding` and `scan_residual <= 6.0` voxels (patch satisfied at `>=95%` ROI quads).
- **Splicing area**: same area-weighted fraction under relaxed splicing thresholds (`spiral_residual <= 0.495 * dr_per_winding`, `scan_residual <= 12.0` voxels; patch satisfied at `>=90%` ROI quads).

### 6. Human `verified_patches_100226` Evaluation & `v1` 13-Config Sensitivity Audit
- **Human Verified Patches Evaluation (`scripts/eval_verified_patches.py`, `results/phercparis4_verified_patches_eval.json` vs `v1` `s_theta = +1.0` baseline `results/phercparis4_verified_patches_eval_s_pos1_v1.json`):** Evaluating an evenly indexed `500`-patch draw across sorted patch directories (`np.linspace`, never used as solver inputs) yields **`426` patches** with `>=10` finite vertices inside solved `winding_field.npz` Z bounds (`985,074` vertices evaluated, **`83.55%` mean domain coverage**; distinct from the `361` valid-quad patches / `751,952` quad centers inside the downstream `z=[8500, 17000)` ROI). After release audit checked multi-turn sheet `0000_low_band_final` (`193,297` vertices) against ScrollPrize's CW winding sign (`s_theta = -1.0`), running `--spiral-sense auto` (`c_harm = -0.568` from raw rays alone, unchanged hyperparameters) eliminates `0000_low_band_final` from the top-5 worst-span patches (where `span_95_05` dropped from `22.72` wraps); because `0000_low_band_final` accounts for `19.6%` of evaluated vertices (`193,297 / 985,074`), fixing it drives most of the pooled vertex gains (**`vertex_mae_from_patch_median` `-69.3%` (`1.653 -> 0.507` wraps)**, **`vertex_within_0p50_frac` `+13.8 pp` (`47.61% -> 61.40%`)**, **`vertex_within_0p25_frac` `27.54% -> 35.44%`**), whereas patch-level distribution shifts are modest (**`patch_within_0p50_mean_frac` `78.44% -> 79.24%`**, median within-patch `std` `0.349 -> 0.338` wraps, `patch_std_le_0p35_frac` `50.47% -> 52.82%`, and `patch_span_le_1p0_frac` unchanged at `41.78%`). Across raw shards vs Stage-3 purified shards, inter-ray sign-flip observations move from **`12 / 36,212`** (`3.31` per `10k` multi-ray patch-pair obs) to **`8 / 36,137`** (`2.21` per `10k` obs; small counts, directional only).
- **Hyperparameter Sensitivity (`scripts/run_sensitivity.py`, `results/phercparis4_sensitivity.json`, `v1` explicit `s_theta = +1.0` reference):** Varying `refine_reg_weights` (`0.5×`/`2.0×`), `huber_delta` (`0.5×`/`2.0×`), `refine_lrs` (`0.5×`/`2.0×`), `coarse_spacing` (`48`/`64`/`80`), `refine_spacings` (`16`/`24`/`32`), and `interval_residual_threshold` (`0.50`/`0.65`/`0.80`) on `relative_windings.json` across **`13`** configurations holds `RW MAE` inside **`0.4219–0.4370`** (`0.4271` default) and `RW Exact` inside **`71.06%–72.46%`** (`72.00%` default). All `v2` runs (`PHercParis4` and `PHerc0332`) keep these default hyperparameters unmodified.

### 7. Generalization to an Unseen Second Public Scroll: `PHerc0332` (`ACW`, Auto Chirality)
Without any scroll-specific solver hyperparameter retuning, we evaluated `vesuvius-windsync` on an unseen second public scroll, **`PHerc0332`** (`volume_uuid = 20251211183505`, **`ACW` spiral outward sense**, `9.6 um` L2 ROI `z=[1800, 4500)` derived from `2.399 um` base shape `[33592, 15761, 15761]`).

- **Public Data Provenance:** All `PHerc0332` inputs are public Vesuvius Challenge releases (`scripts/download_pherc0332.py`): `umbilicus.json`, `spiral-scroll.json`, `slice_lines/PHerc0332_vcslices.volpkg.json/`, `anchors/anchors_{held,train}_records.json`, `wc21/m1121seam22_wc21.vcobj`, and `fr20/inputs/overrides_Vb_FR20_s1_25k.json` from [`dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/`](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/); CT volume from `s3://vesuvius-challenge-open-data/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr` (`L2 = 9.596 um`). The `69,025`-ray / `1,200,996`-crossing `9 um` winding-inference shards are **author-generated** from that public CT volume and `umbilicus.json` using public Hugging Face weights [`scrollprize/winding_model_9um`](https://huggingface.co/scrollprize/winding_model_9um) (`ckpt_final.pth`) executed via upstream [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/neural_tracing/winding_models) (`infer_winding_volume.py` followed by `export_spiral_supervision.py`).

- **Standalone Zero-Label 3D Solve (`--spiral-sense auto`, `results/pherc0332_track3_v2/standalone_diag.json`):** From dense `9 um` winding-model ray probes (`69,025` raw rays, `1,200,996` crossings), `windsync solve --spiral-sense auto` finishes in **`31.80s`** (`Stage 1: 1.42s`, `Stage 2: 29.56s`, `Stage 3: 0.52s`), purifies `69,057` rays (`1,200,518` crossings, `3` rays re-oriented, `510` corrupted intervals split, interval residual `p50 = 0.0625`, `p90 = 0.1707`), and automatically selects **`s_theta = +1.0`** (`c_harm = 0.6868` in `[z, y, x]` coordinates). Verified directly against held-out annotations in ROI:
  - **Frozen `slice_lines` within-sheet unwrapped `std` (`51 / 51` human lines):** `2.022` (`s=-1.0`) -> `1.269` (`s=0.0`) -> **`0.894`** (`s=+1.0`).
  - **Held-out anchor fibers (`anchors_held`, `15 / 15` ROI fibers, `1,755` points):** `MAE = 0.716`, `median_abs = 0.557`, `median_slope = 1.0800`.
- **Downstream `fit_spiral.py` A/B (`z=[1800, 4500)`, `4,000` steps, seeds `0, 1`, MI250X, `0` NaN steps; `scripts/eval_pherc0332.py`, `results/pherc0332_eval.json`):**

| Regime & Arm (2-Seed Mean; Std `ddof=1` in JSON) | Slice Coverage ↑ | `slice_f025_cens` ↑ | `slice_f05_cens` ↑ | Slice Med `\|err\|` ↓ | Slice Jumps `/1k` ↓ | Held Anchor Off-Rate (`>0.25`) ↓ | Held Anchor Centered Acc ↑ | Train Anchor Off-Rate ↓ | Train `satisfied_patches` (`79,971`) ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Mode A Pure (`pure_raw`, no patches/fibers)** | `54.31%` | `5.80%` | `11.13%` | `1.320` | `11.05` | `92.91%` | `13.62%` | `94.26%` | `—` |
| **Mode A Pure + WindSync (`pure_ws`)** | **`99.36%`** (**`+82.9%`**) | **`22.47%`** (**`3.87×`**) | **`43.25%`** (**`3.89×`**) | **`0.587`** (**`-55.5%`**) | **`5.17`** (**`-53.2%`**) | `96.92%` (`+4.3%`) | **`36.70%`** (**`2.69×`**) | `97.34%` | `—` |
| **Mode B `wc21` Baseline (`wc21_raw`, patches+fibers+seam anchors)** | `100.00%` | `47.83%` | `78.39%` | `0.264` | `0.733` | `30.54%` | `62.39%` | `16.31%` | `14,263` (`12.94%` area-w) |
| **Mode B `wc21` + WindSync (`wc21_ws`)** | `100.00%` | **`48.12%`** (`+0.6%`) | **`78.71%`** (`+0.4%`) | **`0.261`** (`-0.8%`) | **`0.647`** (**`-11.7%`**) | **`30.14%`** (`-1.3%`) | `61.97%` (`-0.7%`) | **`15.84%`** (**`-2.9%`**) | **`14,619`** (**`13.43%`** area-w) |

- **Notes on `PHerc0332` `wc21` protocol:** Mode B initializes the full multi-source `wc21` object store (`183,179` surfaces with `79,991` ROI-loaded patches / `79,971` scored in `satisfaction_metrics_fitted.json`, `181,462` fibers, `209` `seam-anchors` PCLs, `0` tracks selected; `799` UUIDs excluded via `overrides_Vb_FR20_s1_25k.json`; single-stage runs record `frozen_held_patches` `matched = 0/597` because training `satisfied_fitted.json` is keyed by UUIDs whereas `holdout_eval_set.json` indexes `.tifxyz` held-out names via a separate pass — saved in `results/pherc0332_track3_v2/wc21_satisfaction_and_inputs.json`) with `input_use_tracks=false` and `input_use_gradient_magnitude=false` at `4,000` steps (`z=[1800, 4500)`). Even on top of that heavily supervised baseline, continuous 3D WindSync supervision reduces `slice_lines` winding jumps by **`-11.7%`** (`0.733 ± 0.033 -> 0.647 ± 0.033 /1k`), lowers train-anchor off-rate (`16.31% -> 15.84%`), reduces equal-fiber held-out anchor off-rate (`34.81% -> 34.27%`), and increases training `satisfied_patches` (`14,354` & `14,172` -> `14,614` & `14,624`, area-weighted `12.94% -> 13.43%`; boundary-satisfied `16,127` & `15,869` -> `16,447` & `16,466` / `79,971`), while across `n=2` seeds `slice_lines` accuracy shifts are `+0.29 pp` (`47.83% -> 48.12%` `f025_cens`, `~2.1×` raw seed std `0.135 pp`; positive per-seed diffs `+0.26` / `+0.31 pp`) and `+0.32 pp` (`78.39% -> 78.71%` `f05_cens`, within `1×` raw seed std `0.356 pp`; positive per-seed diffs `+0.37` / `+0.26 pp`). On Mode A (`pure`), `pure_ws` improves global sheet consistency (`2.69×` centered fiber alignment, `3.89×` `f05_cens`, `99.36%` vs `54.31%` slice-line coverage), while Mode A pooled off-rate moves from `92.91%` (`pure_raw`, `54.31%` slice coverage) to `96.92%` (`pure_ws`, `99.36%` slice coverage) where unaligned absolute winding offsets remain without patch or anchor supervision.

---

## Visual Results

| PHercParis4 Unified 5-Arm A/B (3 Seeds) | PHerc0332 (`ACW`) Benchmark (`Pure` & `wc21`) |
| :---: | :---: |
| ![PHercParis4 Unified 5-Arm Benchmark](assets/phercparis4_v2_benchmark.png) | ![PHerc0332 Benchmark](assets/pherc0332_benchmark.png) |

### CT Volume Iso-Contours & Unrolled Papyrus Strips (`scripts/render_ct_comparisons.py`)

| `PHercParis4` CT XY Cross-Sections (`Raw` vs `WindSync`) | `PHercParis4` CT XY Cross-Sections (`Fibers+Raw` vs `Fibers+WindSync`) |
| :---: | :---: |
| ![Paris4 Raw vs WindSync CT XY](assets/paris4_raw_vs_windsync_xy.png) | ![Paris4 Fibers+Raw vs Fibers+WindSync CT XY](assets/paris4_fibers_raw_vs_windsync_xy.png) |

`PHercParis4` Unrolled Papyrus Strips (`Fibers+Raw` vs `Fibers+WindSync`; note natural delamination air pockets at `z=15552`):

![Paris4 Fibers+Raw vs Fibers+WindSync Unwrap](assets/paris4_fibers_raw_vs_windsync_unwrap.png)

| `PHerc0332` CT XY (`Pure Raw` vs `Pure WindSync`) | `PHerc0332` Unrolled Strips (`Pure Raw` vs `Pure WindSync`) |
| :---: | :---: |
| ![PHerc0332 Pure Raw vs WindSync CT XY](assets/pherc0332_pure_raw_vs_windsync_xy.png) | ![PHerc0332 Pure Raw vs WindSync Unwrap](assets/pherc0332_pure_raw_vs_windsync_unwrap.png) |

| `PHerc0332` CT XY (`wc21+Raw` vs `wc21+WindSync`) | `PHerc0332` Unrolled Strips (`wc21+Raw` vs `wc21+WindSync`) |
| :---: | :---: |
| ![PHerc0332 wc21+Raw vs WindSync CT XY](assets/pherc0332_wc21_raw_vs_windsync_xy.png) | ![PHerc0332 wc21+Raw vs WindSync Unwrap](assets/pherc0332_wc21_raw_vs_windsync_unwrap.png) |

<details>
<summary>Additional Standalone Auto-Chirality (<code>s_theta = -1.0</code>) Figures & Legacy <code>v1</code> (<code>s_theta = +1.0</code>) Reference Figures (PHercParis4)</summary>

**Regenerated Standalone Auto-Chirality (`s_theta = -1.0`) Figures (`results/phercparis4_eval.json`):**

| Whole-Scroll Winding Field & Defect Atlas (`s_theta = -1.0`) | Quantitative Benchmarks (`s_theta = -1.0`) |
| :---: | :---: |
| ![Winding Field Slices](assets/phercparis4_winding_field_slices.png) | ![Benchmarks](assets/phercparis4_benchmarks.png) |

![Same-Windings Consistency and Interval Residuals](assets/phercparis4_same_windings_consistency.png)

**Legacy `v1` (`s_theta = +1.0`) Reference Figures** (`results/phercparis4_downstream_ab.json`, `results/phercparis4_verified_patches_eval_s_pos1_v1.json`, `results/phercparis4_sensitivity.json`; downstream `v1` 3-arm figure superseded by `assets/phercparis4_v2_benchmark.png` above):

| Legacy `v1` Downstream 3-Arm A/B (`s_theta = +1.0`) | Legacy `v1` Sensitivity Sweep & `s_theta = +1.0` Verified Patches |
| :---: | :---: |
| ![Downstream Multi-Seed A/B](assets/downstream_ab_comparison.png) | ![Verified Patches and Sensitivity](assets/verified_patches_and_sensitivity.png) |

</details>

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

# 2. Solve whole-scroll 3D winding field (`--spiral-sense auto` also works for CW/ACW), purify shards, export VC3D constraints, & run eval
windsync solve \
  --winding-dir ./data/PHercParis4/winding_inference \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --out-dir ./outputs/phercparis4 \
  --spiral-sense auto \
  --eval-data-dir ./data/PHercParis4 \
  --visualize \
  --num-threads 32
```

### Evaluate Unseen Scrolls & Render CT Cross-Section / Unwrap Comparisons

```bash
# Score any checkpoint against PHerc0332 frozen slice_lines & anchor fibers
python scripts/eval_pherc0332.py \
  --ckpt ./checkpoint_fitted.ckpt \
  --umbilicus ./data/PHerc0332/umbilicus.json \
  --spiral-fitting-dir /path/to/villa/spiral-fitting \
  --slice-lines-dir ./data/PHerc0332/slice_lines/PHerc0332_vcslices.volpkg.json \
  --held-records ./data/PHerc0332/anchors_held_records.json \
  --train-records ./data/PHerc0332/anchors_train_records.json \
  --out-json ./eval_0332.json

# Render side-by-side CT XY contours and unrolled strips referenced to WindSync sheets
python scripts/render_ct_comparisons.py \
  --baseline-label "Raw Winding Model" --baseline-ckpt ./raw.ckpt \
  --windsync-label "WindSync Field" --windsync-ckpt ./ws.ckpt \
  --ct-zarr ./data/PHercParis4/ct.zarr/2 \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --spiral-fitting-dir /path/to/villa/spiral-fitting \
  --z-slices 9280 11456 13504 15552 \
  --gt-json ./data/PHercParis4/same_windings.json \
  --unwrap-reference windsync \
  --out-xy ./paris4_xy.png --out-unwrap ./paris4_unwrap.png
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
  --inputs /path/to/inputs_purified.json \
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
