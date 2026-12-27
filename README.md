# vesuvius-windsync

**Global 3D Winding Field Solver, CT-Guided SINA (`v4.0.0`), Pure-PyTorch WSM v3 Bridge (`v4.1.0`), Hodge-Grounded Untwisted Tile Fusion (`v4.2.0`), and CUDA Screened Poisson + Zero-Jump Cosine Blending (`v4.3.0`) for Vesuvius Challenge Scroll Unwrapping**

`vesuvius-windsync` turns local single-ray crossing probes (`WindingInferenceStore`) or per-tile [`scrollprize/winding_surface_model_v3`](https://huggingface.co/scrollprize/winding_surface_model_v3) predictions into one globally consistent 3D continuous winding field $W(z, y, x) = \tilde{U}(z, y, x) + s_\theta \theta / (2\pi)$ (built from a branch-cut-free untwisted potential $\tilde{U}$ plus exact analytical spiral phase) — no human labels as solver inputs, drop-in compatible with [`ScrollPrize/villa/spiral-fitting`](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting) and VC3D OME-Zarr / `PointCollections`.

### 1. What's New in `v4.3.0`: CUDA GPU Screened Poisson, Zero-Jump Chunk Blending, 4-Scroll Matrix (`96/103` Overall, `59/66` Transfers) & Downstream `fit_spiral.py`

`v4.3.0` extends `v4.2.0` (`a844eadb`, annotated tag `v4.2.0`) with four production upgrades verified across **4 scrolls (1 selection scroll + 3 frozen-preset transfers without retuning: frozen `PHerc0800` plus 2 newly added blind WSM v3 scrolls `PHercParis4` and `PHerc0332`)**, live **NVIDIA Tesla T4 CUDA**, and **unmodified downstream `ScrollPrize/villa/spiral-fitting/fit_spiral.py`** (`286/286` strict `pytest -W error` on both `Zarr 2.18.7` and `Zarr 3.5.0`, `zarr>=2.16,<4`; `chunk_blend_margin=0` bit-identical across `557,032` float64 words in the EPYC float32-tile parity audit):

- **PyTorch CUDA GPU Screened Poisson (`poisson_device="auto"|"cpu"|"cuda"`, `poisson_gpu_dtype="float32"|"float64"`):** On a live NVIDIA Tesla T4 (`15,360 MiB / 15.0 GiB`, [`results/v4/wsm_v43_cuda_gpu_and_seam_benchmark.json`](results/v4/wsm_v43_cuda_gpu_and_seam_benchmark.json)), an isolated `(112, 432, 432)` (`20.9M`-voxel) Screened Poisson solve vs the Colab 2-vCPU float64 CPU baseline runs **`28.8×` faster** in `float32` (`25.54s -> 0.887s`, `566 MiB` VRAM, `max |Δ| = 6.02e-5 w`) and **`16.3×` faster** in `float64` (`1.568s`, `805 MiB` VRAM, `max |Δ| = 7.11e-15 w`) on `PHerc0800`, and **`26.4×` (`19.09s -> 0.723s`, `558 MiB`, `5.96e-5 w`) / `12.7×` (`1.503s`, `797 MiB`, `2.84e-14 w`)** on `PHerc0139`. Full-scroll GPU parity vs 16-core EPYC CPU: on matched `PHerc0800` literal `strong_poisson_preset()` (`(64,256,256), m=16`), EPYC CPU (`312.8s`), T4 `float32` (`753.4s`, `838 MiB` VRAM), and T4 `float64` (`845.7s`, `1,309 MiB` VRAM) agree to all 4 stored decimal places on segment accuracy (`std = 0.1869 w`, `acc@0.5 = 95.24%`) and within `<= 2e-6 w` on cross-chunk Z/Y/X `p95` (`0.003036 / 0.004556 / 0.007416–7`); on matched `c384, m=0` (`PHerc0139` & `PHerc0800`), T4 `float32` agrees with EPYC CPU to 4 decimals on `SEG std` (`0.4112` / `0.1872`) and within `<= 2.4e-6 w` on cross-chunk `p95`. On `PHerc0139`, a low-RAM non-preset T4 overlap run (`chunk_shape=(16,256,256), margin=8`, `242 MiB` VRAM, `616` chunks, chosen to fit the `12.7 GB` Colab host RAM cgroup) scores `std = 0.4112 w, acc@0.5 = 77.76%` with cross-chunk interface `p95` matching its own interior `±1`-voxel controls (`Z: 0.002060` vs `0.002027/0.002007`, `Y: 0.007882` vs `0.007430/0.007229`, `X: 0.005506` vs `0.005451/0.005399` across `28.8M` interface samples). *(Host-accumulation note: full-scroll fusion wall time [`fuse_s`, excluding `sync_s`/`global_p0_s`] on a 2-vCPU Colab VM is CPU tile-accumulation bound across `267s–1,818s` [`267.1s` `0800 c384 m0 f32`, `459.1s` `0139 c384 m0 f32`, `753.4s` `0800 preset f32`, `845.7s` `0800 preset f64`, `1,818.3s` `0139 cz=16 m8 f32`]; on a 16-core EPYC host, full-scroll CPU streaming is faster across `208s–429s` [`207.7s` `0800 c384 m0` to `429.1s` `0139 native_preset_m16`].)*
- **Zero-Jump Overlapping Cosine Chunk Blending (`chunk_blend_margin=16`):** Solves each Poisson chunk with an extended halo and blends the untwisted potential $\tilde{U}$ across chunk interfaces using complementary raised-cosine weights before restoring $s_\theta \theta / (2\pi)$. Drops cross-chunk interface `p95` onto the interior `±1`-voxel noise floor: **`-66.7% / -59.9% / -67.2%`** (Z/Y/X on `PHerc0139`), **`-50.6% / -43.0% / -20.5%`** (Z/Y/X on `PHerc0800`), and `<= 0.00037 w` above the interior control mean (max single-side gap `0.00053 w` on `PHerc0332` Y lower control) across `40M` boundary samples on blind `PHercParis4` and `PHerc0332`.
- **One-Line Presets & Zarr 2/3 Support:** `WSMSyncConfig.strong_preset()` + `WSMFusionConfig.strong_poisson_preset()` expose the frozen cross-scroll configuration in two calls with `zarr>=2.16,<4`.
- **4-Scroll Frozen-Preset Matrix (`96/103` Overall Paired Wins, `59/66` Out-of-Scroll Transfers, Zero Retuning — [`results/v4/wsm_v43_blind_4scroll_and_ink_benchmark.json`](results/v4/wsm_v43_blind_4scroll_and_ink_benchmark.json)):**
  *(For direct `v4.2.0` parity, `PHerc0139` and `PHerc0800` main table cells report `chunk_shape=(64,384,384), poisson_tol=1e-4, margin=16`; literal `(64,256,256)` preset scores are shown in parentheses and recorded under `native_preset_m16`. `PHerc0800` appeared in `v4.2.0` ablations and is evaluated frozen; `PHercParis4` and `PHerc0332` are newly added blind WSM v3 transfers.)*

| Scroll & Transfer Role | Chirality & GT | Upstream `drop_cut` (`SEG std` / `acc@0.5`) | `v4.3.0 Strong+P12 m=16` (`SEG std` / `acc@0.5`) | Paired Wins vs Upstream | Matched Mid-Z Seam `p95` Δ | Additional Human Metrics |
| --- | --- | ---: | ---: | :---: | ---: | --- |
| **`PHerc0139`** (Selection, `859` tiles) | ACW (`+1`, auto), `37` `.tifxyz` | `0.5375 w` / `70.88%` | **`0.4112 w` / `77.75%`** *(unr `77.77%`; nat c256 `0.4112 / 77.75%`)* | **`37/37` (100%)** | **`-10.9%`** (`0.0154 → 0.0138`) | Cross-chunk Z/Y/X `-66.7%/-59.9%/-67.2%` |
| **`PHerc0800`** (Frozen transfer, `600` fg tiles / `604` cached) | CW (`-1`, auto), `6` `.tifxyz` | `0.1932 w` / `94.90%` | **`0.1872 w` / `95.25%`** *(nat c256 `0.1869 / 95.24%`)* | **`6/6` (100%)** | **`-29.2%`** (`0.0177 → 0.0125`) | Cross-chunk Z/Y/X `-50.6%/-43.0%/-20.5%` |
| **`PHercParis4`** (New blind transfer, `2,338` tiles, `z=[10240,10752)`) | CW (`-1`, explicit*), `20` patches | `0.2863 w` / `81.41%` | **`0.2805 w` / `83.41%`** | **`13/20` (65%)** | **`-39.6%`** (`0.0399 → 0.0241`) | `451` rel-w MAE `0.4165→0.3804` (`-8.7%`, `97.1%` ≤1w); `28.5k` same-w ≤1w `74.9%→85.2%` (`+10.3 pp`) |
| **`PHerc0332`** (New blind transfer, `1,773` tiles, `z=[2368,4000)`) | ACW (`+1`, auto), `40` `slice_lines` | `1.0758 w` / `40.54%` *(raw `1.3226`)* | **`0.9583 w` / `42.55%`** | **`40/40` (100%)** | **`-19.4%`** (`0.0237 → 0.0191`) | `med Δ = -0.1276 w`, CI `[-0.1514, -0.1103]`; Global P0 alone `0.8423 w` (`45.47%`) |

*\*`PHercParis4` thin-slab chirality audit:* On the full `18,946`-slice `PHercParis4` scroll, Stage-1 `c_harm_ray = -0.5681 < 0` detects CW `s_theta = -1.0`. On this thin `512`-slice crushed-core WSM slab (`z=[10240, 10752)`), Stage-1 `s_theta="auto"` selected `+1.0`, while the separate `raw_tile_circulation_audit` (recorded in the JSON) is mixed-sign (`-0.0925` at `r=300`, `+0.4832` at `r=500`). Both explicit CW `s_theta=-1.0` (table above) and thin-slab `auto=+1.0` (`std=0.2759`, `13/20` wins, `rel-w MAE 0.3839`, `same-w ≤1w 86.5%`, `-39.6%` seam) are recorded side-by-side in `results/v4/wsm_v43_blind_4scroll_and_ink_benchmark.json`.

- **Downstream Unmodified `ScrollPrize/villa/spiral-fitting/fit_spiral.py` Head-to-Head on Blind `PHerc0332` (`z=[2368, 4000)`, `3 arms × 2 seeds`, `4,000` steps, zero human labels):**

| Downstream Arm (`2 seeds: s0, s1`, unmodified `fit_spiral.py`) | `slice_lines` `f05` ↑ | `f05_cens` ↑ | `f025` ↑ | `med_abs` ↓ | `jumps/1k` ↓ | Unrolled Area (`w16..36`) | `32 µm` `Dataset001_Ink` (`cm²` / `line` / `col`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `upstream_drop_cut` (Villa `tiled_stitch.py`, `s_theta=0` raw chart) | `0.1592` (`0.1599 / 0.1586`) | `0.0437` | `0.0798` | `1.5121 w` | `6.65` | `111.26 cm²` | **`0.6183 cm²`** / `0.752` / `0.103` |
| `vanilla_wsm` (Pure WSM v3 rays, unmodified `fit_spiral.py`) | `0.1884` (`0.1906 / 0.1862`) | `0.0465` | `0.0955` | `1.4221 w` | **`2.65`** | `103.06 cm²` | `0.4617 cm²` / `0.707` / `0.091` |
| **`v43_strong_p12` (WindSync `v4.3.0` Strong+P12 `m=16`)** | **`0.1953`** (`0.1895 / 0.2010`) | **`0.0498`** | **`0.0986`** | **`1.3393 w`** | `6.85` | **`118.58 cm²`** | `0.4032 cm²` / `0.726` / `0.101` *(s0 `0.133`)* |

- **Limitations & Explicit Trade-Offs:**
  - *Downstream `PHerc0332` accuracy vs trade-offs:* Supervising unmodified `fit_spiral.py` with `upstream_drop_cut` *degrades* geometric accuracy below pure-ray `vanilla_wsm` (`f05 -15.5%`, `med_abs +6.3%`), whereas **`WindSync v4.3.0 Strong+P12`** beats **both** `upstream_drop_cut` (`f05 +22.6%`, `f025 +23.5%`, `f05_cens +14.1%`, `med_abs -11.4%`) and `vanilla_wsm` on 2-seed means (`f05 +3.6%`, `f05_cens +7.1%`, `f025 +3.3%`, `med_abs -5.8%`; note seed `s0` `f05/f025` is `0.1895 / 0.0955` vs `vanilla` `0.1906 / 0.0964`, while `med_abs` and `f05_cens` beat `vanilla` on both seeds). Two explicit trade-offs remain on this 4,000-step thin-slab (`488 px`-tall, 0-fiber) run: (i) dense field supervision raises `jumps/1k` from `2.65` (`vanilla_wsm`) to `6.65–6.85`, and (ii) all pure-WSM arms yield sparse (`<0.62%` foreground) `32 µm` `Dataset001_Ink` predictions where `upstream_drop_cut` predicts higher raw ink area (`0.618 cm²`) than `vanilla_wsm` (`0.462 cm²`) and `v4.3.0` (`0.403 cm²`), alongside per-arm unrolled-area and `dr_per_winding` differences (`upstream_drop_cut` `20.36 vx` / `111.3 cm²`, `vanilla_wsm` `19.59 vx` / `103.1 cm²`, `v4.3.0` `20.41 vx` / `118.6 cm²`) at `med_abs ~1.34–1.51 w`.
  - *`margin=16` compute & RAM overhead:* Eliminating chunk-boundary seams adds `+61%` EPYC stream time (`236.7s -> 380.3s`) and `+75%` peak RSS (`18.2 -> 31.7 GiB`, `18,593 -> 32,469 MiB`) on `PHerc0139`, and `+49%` stream time / `+45%` peak RSS on `PHerc0800`, while leaving `SEG std` unchanged (`0.4112` / `0.1872`).
  - *`PHercParis4` paired CI & Global P0:* On `PHercParis4`'s 20 patches, the paired `std` CI `[-0.1163, +0.0179]` crosses zero, `acc@0.25` shifts slightly (`0.6434 -> 0.6384`), and `global P0` alone achieves higher `acc@0.5` (`86.51%` vs `83.41%`) despite higher `SEG std` (`0.3297` vs `0.2805 w`).

| Blind Out-of-Scroll Transfers (`PHercParis4` CW `z=10343` & `PHerc0332` ACW `z=3136`): CT, Upstream `drop_cut` vs `v4.3.0` `cos(2πW)` & Signed Seam Reduction (`-39.6%` / `-19.4%`) |
| :---: |
| ![v4.3 Blind PHercParis4 and PHerc0332 Plates](assets/v43_blind_paris4_and_pherc0332_plates.png) |

| `v4.3.0` Summary: Live Tesla T4 CUDA Speedup (`26.4×–28.8×` f32 / `12.7×–16.3×` f64), Zero-Jump Chunk Blending (`-20.5%` to `-67.2%` Z/Y/X), 4-Scroll Matrix (`96/103` Wins) & Blind `PHerc0332` `fit_spiral.py` |
| :---: |
| ![v4.3 CUDA Seam and 4-Scroll Summary](assets/v43_cuda_seam_and_4scroll_summary.png) |

### 2. Two-Scroll Real-Data Ablations (`v4.2.0`): Hodge-Grounded Untwisted Tile Fusion vs Upstream `ScrollPrize/villa` `tiled_stitch.py`

`v4.2.0` introduces **Hodge-Grounded Untwisted Tile Synchronization & Streaming Zarr Fusion** (`vesuvius_windsync/wsm_sync.py`, `vesuvius_windsync/wsm_fusion.py`), `aniso_v4.py` P0 global solver fixes (`min_spacing`/`max_spacing`/`min_abs_trend` propagation, opt-in `eps_fill_mode="support_aware"`, `skip_coarser_refine_levels=True`), and direct VC3D / `fit_spiral.py` handoff (`windsync import-fused`, `WindingField.from_fused_zarr`). Each non-umbilicus tile's azimuth is lifted into a shared canonical untwisted potential $\psi_t = \sigma_t \phi_t - s_\theta \tilde{\theta}_t / (2\pi)$ (excluding umbilicus-enclosing tiles from ground votes, lifted offsets, anchors, and fusion so no $2\pi$ cut leaks into the offset solve or fused gradients), grounded to WindSync's global Hodge potential, and fused in bounded-memory chunks with optional screened Poisson seam polish.

**Single-preset cross-scroll result (`43/43` paired segment wins across BOTH scrolls):** Anchoring to `v4.2`'s support-aware P0 global field (`anchor_sigma=0.002`, `60` IRLS passes, `enable_octant_split=False`) + screened Poisson polish (`screening_length_cells=12`, `halo_cells=24`, `60` CG) — selected on `PHerc0139` and evaluated **frozen (zero retuning)** on `PHerc0800` — beats upstream `ScrollPrize/villa` `tiled_stitch.py` on **every evaluated public `.tifxyz` segment on both scrolls** (`results/v4/wsm_v42_two_scroll_benchmark.json`, fully standalone via `scripts/benchmark_wsm_v42_two_scrolls.py` and `scripts/render_v42_plates.py`):
- **`PHerc0139` (Full 360°, `859` tiles, `37` segs, `201,762` exact matched pts):** `0.5375 -> 0.4112 w` (**`-23.5%`**, `3.83×` lower than `v4.0 HF`), `acc@0.5w 70.88% -> 77.78%` (`+6.90 pp`), **`37/37` wins** (med `Δ = -0.1123 w`, 95% CI `[-0.1299, -0.0932]`), shared-foreground `mid-z` seam `p95` `0.01544 -> 0.01377` (`-10.8%`). On the stricter `199,148`-pt tile-only support mask (zero fallback corners), it still wins **`37/37`** (`0.4112` vs `0.5375 w`, `77.96%` vs `71.12%`).
- **`PHerc0800` (Frozen out-of-scroll transfer, zero retuning, `600` tiles, `6` segs, `16,873` matched pts):** `0.1932 -> 0.1872 w` (`-3.1%` vs `drop_cut`, `-1.7%` vs best upstream `integer_shift_cut` `0.1904 w`, `8.43×` lower than `v4.0 HF`), mean std `0.2207 -> 0.2092 w` (`-5.2%`), `acc@0.5w 94.90% -> 95.26%`, **`6/6` (`100%`) paired wins** (med `Δ = -0.0109 w`, 95% CI **`[-0.0190, -0.0048]`**), shared-foreground `mid-z` seam `p95` `0.01765 -> 0.01246` (**`-29.4%`**), with **zero octant splits**.

*(All results below come from the final standalone `248/248`-test release code on a 16-core EPYC CPU with matched finite-point segment evaluation, shared 6-neighbor foreground seam stencils [`771,719` voxels on `PHerc0800`, `2,531,576` on `PHerc0139`], true `k=1` + `k=5` pooled rays, foreground-masked `theta0_seam_audit`, exact `vertex: index * 4` HF L2 sampling, and post-guard `z2_stats` verified sign-identical [`diffs_all = 0`] on both scrolls.)*

| `PHerc0800` (Frozen Transfer, `600` WSM v3 `192³` tiles, `6/6` `.tifxyz` segs, `16,873` pts): Upstream `drop_cut` (`0.1932 w`) vs `v4.2.0` Strong Hodge + Poisson `l=12` (`0.1872 w`, `95.26%`, `6/6` wins, `-29.4%` matched seam) |
| :---: |
| ![v4.2 PHerc0800 Real-Data Head-to-Head](assets/v42_pherc0800_head_to_head.png) |

| Full-360° `PHerc0139` (`859` WSM v3 `192³` tiles, `37/37` `.tifxyz` segs, `201,762` matched pts): Upstream `drop_cut` (`0.6093` raw / `0.5375 w` unw) vs `v4.2.0` Strong Hodge + Poisson `l=12` (`0.4112 w`, `77.78%`, `37/37` wins, `-10.8%` matched seam) |
| :---: |
| ![v4.2 PHerc0139 Real-Data Head-to-Head](assets/v42_pherc0139_head_to_head.png) |

**Unified Two-Scroll Apples-to-Apples Benchmark on Shared WSM v3 Predictions (`results/v4/wsm_v42_two_scroll_benchmark.json`, `192³` inputs → `96³` stride-2):**

| Scroll & Eval Truth | Method | `SEG std` ↓ | `acc@0.5w` ↑ | `k=1` Ray `slope` (`MAE`) | Shared `mid-z` Seam `p95` (`vol`) ↓ | Paired vs Upstream `drop_cut` (Exact Matched Points) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`PHerc0800`** (`600` tiles, `6` segs, `16,873` matched pts, CW `s_theta=-1.0`) | Published `v4.0.0` HF L2 (old rays) | `1.5779 w` | `31.02%` | `1.0451` | — | `8.43×` higher std than `v4.2.0` Strong+P12 |
| | Upstream `villa` `tiled_stitch.py` (`drop_cut`, `12.9s` EPYC) | `0.1932 w` | `94.90%` | `0.9995` (`0.0199`) | `0.01765` *(own `0.01724`)* | Reference (`mean 0.2207 w`, PR `#3077`-style outward sign) |
| | Upstream `villa` `tiled_stitch.py` (`no_cut` / `integer_shift_cut`) | `0.1927` / `0.1904 w` | `94.91%` / `94.98%` | `0.9996` / `0.9994` | `0.01722` / `0.01761` *(own)* | Best upstream baseline (`0.1904 w`, `12.6s` EPYC) |
| | WindSync `v4.1.0` Global Hodge (`Aniso-CG H=24`, `28.3s`) | `0.2878 w` | `89.84%` | `0.9838` *(50/50 HO)* | — | Closed `v4.1` open `slope` check (`0.9838`, zero collapse) |
| | WindSync `v4.2` Global P0-fixes (`support_aware + skip_coarser`, `19.5s`) | `0.2958 w` | `89.45%` | `0.9931` *(eval)* | — | `-31%` faster solve, slope `0.9838 -> 0.9931` |
| | `v4.2.0` Untwisted Unanchored (`split=0`, `sync 25.0s, fuse 12.8s`) | `0.2403 w` | `93.61%` | `0.9992` (`0.0192`) | `0.02198` (`0.02082`) | `0/6` paired (`med +0.0468 w`); streaming fusion `12.8s` |
| | `v4.2.0` Hodge-Grounded (`v4.1` anchor, `σ=0.20`, `split=0`, default) | `0.2390 w` | `93.69%` | `0.9998` (`0.0218`) | `0.02460` (`0.11568`) | `0/6` paired (`med +0.0456 w`); conservative library default |
| | `v4.2.0` Hodge-Grounded + Octant (`550` split) + Poisson (`l=8`) | `0.1876 w` | `95.01%` | `0.9980` (`0.0345`) | **`0.01217`** (`0.01136`) | `2/6` paired (`med +0.0075 w`, CI `[-0.0056, +0.0177]`, `-31.1%` seam) |
| | `v4.2.0` Strong Hodge (`P0, σ=0.002, 60 iters, split=0`, plain) | `0.2159 w` | `94.17%` | `1.0025` (`0.0225`) | `0.02619` (`0.15027`) | `2/6` paired (`med +0.0103 w`); `sync 27.5s, fuse 17.6s` |
| | **`v4.2.0` Strong Hodge + Screened Poisson (`l=12`, FROZEN TRANSFER)** | **`0.1872 w`** | **`95.26%`** | **`1.0017`** (`0.0301`) | **`0.01246`** (`0.01255`) | **`6/6` (`100%`) wins, `med Δ = -0.0109 w`, 95% CI `[-0.0190, -0.0048]`, mean `0.2092 w` (`-5.2%`), `-29.4%` matched seam, `0` splits (`sync 27.5s, fuse 145.2s`)** |
| **`PHerc0139`** (Full 360°, `859` tiles, `37` segs, `201,762` matched pts, ACW `s_theta=+1.0`) | Published `v4.0.0` HF L2 (old rays) | `1.5756 w` | `29.69%` | `0.9506` | — | `3.83×` higher std than `v4.2.0` Strong+P12 |
| | Upstream `villa` `tiled_stitch.py` (`drop_cut` raw / unw, `17.6s` EPYC) | `0.6093` / `0.5375 w` | `57.59%` / `70.88%` | `0.9995` (`0.0232`) | `0.01544` *(own `0.01843`)* | Reference (`mean 0.5250 w`); raw field suffers `θ=0` cut seam |
| | Upstream `villa` `tiled_stitch.py` (`no_cut` raw / `int_shift` unw) | `0.5799` / `0.5365 w` | `69.50%` / `70.93%` | `0.9996` / `0.9995` | `0.01741` / `0.01854` *(own)* | Best upstream unwrapped (`0.5365 w`, `17.3s` EPYC; `no_cut` unw `0.6322 w`) |
| | WindSync `v4.1.0` Global Hodge (`Aniso-CG H=24`, `30.6s`) | `0.6535 w` | `52.87%` | `0.9819` *(50/50 HO)* | — | Closed `v4.1` open `slope` check (`0.9819`) |
| | WindSync `v4.2` Global P0-fixes (`Aniso-CG H=24`, `21.7s`) | `0.4904 w` | `68.04%` | `0.9870` *(eval)* | — | `-25.0%` vs `v4.1`, `-8.8%` vs upstream `drop_cut` unw |
| | `v4.2.0` Untwisted Unanchored (`split=0`, `199,148` tile-only pts) | `0.5127 w` | `72.97%` | `0.9987` (`0.0218`) | `0.02993` (`0.02584`) | `36/37` paired (`med -0.0248 w`, CI `[-0.0354, -0.0216]`, `fuse 17.0s`) |
| | `v4.2.0` Hodge-Grounded (`v4.1` anchor, `σ=0.20`, `split=0`, default) | `0.5067 w` | `72.60%` *(nat `72.57%`)* | `0.9988` (`0.0222`) | `0.03007` (`0.03982`) | `34/37` paired (`med -0.0306 w`, CI `[-0.0371, -0.0269]`, `fuse 24.8s`) |
| | `v4.2.0` Hodge-Grounded + Octant (`731` over-split) + Poisson (`l=8`) | `0.5584 w` | `71.52%` | `0.9978` (`0.0390`) | **`0.01238`** (`0.01407`) | **Negative ablation:** over-splitting `85%` of sparse tiles hurts accuracy (`14/37` wins), though Poisson cuts seam `-19.8%` |
| | `v4.2.0` Strong Hodge (`P0, σ=0.002, 60 iters, split=0`, plain) | `0.4245 w` | `77.10%` *(nat `77.08%`)* | `0.9988` (`0.0225`) | `0.03068` (`0.03751`) | **`37/37` wins**, `med Δ = -0.1020 w`, CI `[-0.1152, -0.0790]`, keeps low ray MAE (`sync 39.4s, fuse 23.1s`) |
| | **`v4.2.0` Strong Hodge + Screened Poisson (`l=12`, SELECTED ON 0139)** | **`0.4112 w`** | **`77.78%`** *(nat `77.75%`)* | **`0.9986`** (`0.0347`) | **`0.01377`** (`0.01333`) | **`37/37` (`100%`) wins, `med Δ = -0.1123 w`, 95% CI `[-0.1299, -0.0932]`, mean `0.4196 w` (`-20.1%`), `-10.8%` matched seam (`sync 39.4s, fuse 203.1s`)** |

*(Notes: `k=1` Ray `slope` for `v4.1.0` is strictly disjoint 50/50 ray-split held-out `slope` [`heldout_50pct_rays`]; other rows evaluate up to `80,000` adjacent `k=1` pairs from the seed-42 split (`pooled_k1_k5` evaluates `120,000` true `k=1` + `k=5` pairs, `slope = 1.0018` on `PHerc0800` and `1.0004` on `PHerc0139` for Strong+P12). `raw_tile_circulation_audit` measures `+1.041` and `+1.564` wraps on `100%`-closed `PHerc0139` loops at `r=300, 500` matching `s_theta = +1.0` ACW; partial arcs on `PHerc0800` [`39%–78%` coverage] do not close around the umbilicus. Post-guard `estimate_tile_signs` invariance was verified identically on both scrolls: `PHerc0800` `overlaps 5888 -> 5888`, `ground_edges 597 -> 581` / `600 -> 584`, `diffs_all = 0`; `PHerc0139` `overlaps 6825 -> 6825`, `ground_edges 856 -> 850` / `858 -> 852`, `diffs_all = 0`.)*

### 3. Earlier Multi-Scroll Real-Data Showcase (`PHercParis4`, `PHerc0332`, `PHerc0139`, `PHerc0800`)

| `PHercParis4`: CT XY (`z=10343`, 635 in-frame human `same_windings`, `±30` slices), `9.6 µm` Papyrus Fibers & `32 µm` Ink (`Fibers+Raw` vs `Fibers+v4.0`) |
| :---: |
| ![v4 PHercParis4 Real-Data Side-by-Side Showcase](assets/v4_paris4_real_data_showcase.png) |

| Multi-Scroll Real-Data Comparisons: `PHerc0332` (Matched Seed `s1` Fibers + Ink) & Radial-Only `PHerc0139` / `PHerc0800` (`v3.0` vs `v4.0 SINA` + Ref `.tifxyz`, `±18` slices) |
| :---: |
| ![v4 Multi-Scroll Real-Data Side-by-Side Showcase](assets/v4_multiscroll_real_data_showcase.png) |

*(Generated by `scripts/generate_v4_real_data_showcase.py` directly from unmodified `ScrollPrize/villa/spiral-fitting` checkpoints, real CT OME-Zarr slices, symmetrically selected shared pixel-coordinate windows on independent per-arm `9.6 µm` fiber and `32 µm` `Dataset001_Ink` unrolls [no guaranteed 1:1 anatomical registration across differing unroll widths], and public reference `.tifxyz` segments; metrics match committed `results/` JSONs.)*

### 4. Quantitative Comparison vs Existing `ScrollPrize/villa` Baselines

**A. Downstream `fit_spiral.py` on `PHercParis4` (3 paired seeds, `z=[8500, 17000)`, unmodified `ScrollPrize/villa/spiral-fitting`):**

| Arm (3 Seeds: `0, 1, 2`) | `relative_windings` MAE ↓ | Strict `verified_patches_100226` Area ↑ | Fixed Full-Turn `32 µm` Ink (`cm²`) ↑ |
| --- | ---: | ---: | ---: |
| Existing `fibers_only` (`fit_spiral.py`) | `1.791 ± 0.033` | `8.78% ± 0.42%` | — |
| Existing `fibers_plus_raw` (`fit_spiral.py`) | `1.201 ± 0.019` | `16.19% ± 1.82%` | `3.157 ± 0.237` |
| **`fibers_plus_windsync` (`v3.0`)** | `0.699 ± 0.027` (`-41.8%`) | `28.49% ± 1.39%` (`+76.0%`) | — |
| **`fibers_plus_v4` (`v4.0.0`, SINA)** | **`0.691 ± 0.029`** | **`31.52% ± 0.10%`** (`+15.3 pp`) | **`3.893 ± 0.093`** (`+23.3%` vs raw) |

**B. WSM v3 (`v4.1.0`) 3-Scroll Summary (LUMI MI250X Before / After & `PHerc0332` Negative Result):**
*(3-scroll LUMI table measured on Dec 21 snapshot `58e98823`; `PHerc0332` end-to-end re-verified on released `wsm_bridge.py` `7dd95f9f` in `results/v4/wsm_v3_bridge_benchmark.json`; WSM radial `slope` and head-to-head vs upstream `tiled_stitch.py` are now verified on `PHerc0800` and `PHerc0139` in Section 1 above.)*

| Scroll & Eval Truth | `s_theta` (`--spiral-sense auto`) | `v4.0` Baseline (Before) ↓ | Mode A: Old Rays + WSM `Q` Normals ↓ | Pure WSM v3 + `Aniso-CG` (`β=25, λ=1.0`, Zero Old Store) ↓ | Regime Verdict |
| --- | :---: | ---: | ---: | ---: | --- |
| **`PHerc0800`** (6 `.tifxyz` segs, rank-1 old store) | **`-1.0`** (`CW`, `c_harm < 0`) | `2.3289 w` (`27.64%`) | `1.4390 w` (`-38.2%`, `37.78%`) | **`0.4239 w` (`-81.8%`, `77.40%`)** *(snapshot `58e98823`; `v4.2` Strong+P12 frozen transfer: `0.1872 w` / `95.26%`, `6/6` wins)* | **Pure WSM v3 + `v4.2` Strong+P12 wins `6/6` segs & `-29.4%` seam** |
| **`PHerc0139`** (16 `.tifxyz` segs, rank-1 old store) | **`+1.0`** (`ACW`, `c_harm > 0`) | `1.6249 w` (`22.85%`) | `1.2984 w` (`-20.1%`, `36.38%`) | **`0.7101 w` (`-56.3%`, `52.43%`)** *(snapshot `58e98823`; `v4.2` full-360° 37-seg Strong+P12: `0.4112 w` / `77.78%`, `37/37` wins)* | **Pure WSM v3 + `v4.2` Strong+P12 wins `37/37` segs & `-10.8%` seam** |
| **`PHerc0332`** (51 `slice_lines`, full-rank `winding_inference_v2`) | **`+1.0`** (`ACW`, `c_harm > 0`) | `1.0222 w` (`44.36%`) | **`0.9414 w` (`-7.9%`, `48.23%`)** *(`7dd95f9f`: `0.9363 w`, `-8.4%`)* | **`1.2413 w` (`+21.4%`, `36.65%`)** *(`7dd95f9f`: `1.2432 w`, `36.06%`)* | **Negative result for Pure WSM (`1.2413` vs `1.0222`); use Mode A1 drop-in normals** |

*`s_theta` selection rule (`--spiral-sense auto`):* Estimate Stage-1 Helmholtz-Hodge harmonic loop circulation `c_harm_ray` directly from raw ray crossings (`|c_harm_ray| >= 0.25`): select **`s_theta = -1.0` (`CW`, `dr/dθ > 0`)** when `c_harm_ray < 0` (`PHercParis4`, `PHerc0800`), **`s_theta = +1.0` (`ACW`, reflected `x -> -x`)** when `c_harm_ray > 0` (`PHerc0332`, `PHerc0139`, `PHerc0211`, `PHerc0826`), or `0.0` only when branch-cut-free.

### 5. Quick Run & Public Data

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[dev]"
# 1) Global Hodge solve from WSM v3 store + normals:
windsync solve --winding-dir ./wsm_v3_winding_store --umbilicus ./umbilicus.json \
  --wsm-normals-npz ./wsm_v3_normals.npz --force-aniso-cg --beta-rank1 25.0 --lam-sina 1.0 --out-dir ./out
```

```python
# 2) v4.2.0 Global P0-fixes (support-aware infill + skip coarser refine levels):
from vesuvius_windsync import AnisoV4Config, FieldConfig, solve_winding_field_from_wsm
res = solve_winding_field_from_wsm(
    wsm_store, umbilicus_fn, wsm_nrm, wsm_coh, origin_zyx, span_zyx,
    cfg=FieldConfig(s_theta="auto"),
    v4_cfg=AnisoV4Config(lam_sina=1.0, beta_rank1=25.0, eps_fill_mode="support_aware", skip_coarser_refine_levels=True),
    stage1_solver="aniso_cg",
)

# 3) Fuse aligned WSMTileData predictions on a stride-2 grid.
# This example uses the field above. The original benchmark grounded to v4.1.
from vesuvius_windsync import WSMSyncConfig, WSMFusionConfig, synchronize_wsm_tiles, stream_fused_to_zarr
sync = synchronize_wsm_tiles(tiles, umbilicus_fn, s_theta=res.field.s_theta, global_field=res.field,
                             cfg=WSMSyncConfig(enable_octant_split=False))
stats = stream_fused_to_zarr(sync.tiles, sync.signs, sync.offsets, umbilicus_fn, s_theta=sync.s_theta,
                             out_zarr_path="fused_v42.zarr", grid_origin_zyx=orig, grid_shape_zyx=shape,
                             global_field=res.field, theta_refs=sync.theta_refs,
                             cfg=WSMFusionConfig(enable_screened_poisson=False))
```

#### Opting into overlapping chunks

Use `WSMSyncConfig.strong_preset()` for the sync call above and
`WSMFusionConfig.strong_poisson_preset()` for the stream. Both accept keyword
overrides. The latter solves with a 24-cell halo around each chunk extended
by 16 cells, blends the untwisted field with complementary cosine weights,
then restores the angular term. Setting `chunk_blend_margin=0` retains
disjoint output chunks. The margin may be at most half the chunk size on
each axis that has more than one chunk.

The four float64 sums occupy at most
`32 * min(D, cz + 2 * margin) * H * W` bytes, plus the input tiles,
worker buffers and Zarr I/O. Start with one worker on a GPU. For Poisson,
`poisson_device="auto"` selects CUDA when available for solves of at least
131,072 voxels. Use `"cpu"` for float64 CPU solves or `"cuda"` to require
CUDA. GPU arithmetic defaults to float32 with float64 reductions.
`poisson_gpu_dtype="float64"` selects double precision throughout.

For coverage-sensitive sampling, pass `mask_uncovered=True` to
`evaluate_fused_volume`. It returns NaNs outside the grid and, when
`weight` is present, for queries with an unsupported interpolation corner.
Positive support can include global infill.

#### Reproducing the benchmark

Run from the repository root. Fresh inference requires CUDA, the public Atlas v14 WSM v3 checkpoint and network access for CT data, reference segments, umbilicus geometry and the HF comparison. The runner includes its reference stitcher and scoring helpers.

```bash
python3 -m pip install -e '.[benchmark]'
python3 scripts/benchmark_wsm_v42_two_scrolls.py --scroll both \
  --checkpoint /path/to/winding_surface_model_v3.pt --output-dir v42_two_scroll_out
python3 scripts/render_v42_plates.py --data-dir v42_two_scroll_out --assets-dir v42_two_scroll_out/plates
```

For an offline CPU replay with existing PHerc0139 or PHerc0800 predictions, supply the original cache (`cache_meta.json`, `tiles/`, `wsm_store/`, `wsm_normals.npz`, the umbilicus JSON and `ct_vis_slice.npy`) and local reference directories with `x.tif`, `y.tif` and `z.tif`.

```bash
python3 scripts/benchmark_wsm_v42_two_scrolls.py --scroll PHerc0139 \
  --cache-dir /path/to/pherc0139_cache --segments-dir /path/to/segs \
  --skip-hf --output-dir v42_offline
```

For the overlapping Poisson arm, add `--strong-anchor-only --screening-length 12 --chunk-blend-margin 16 --poisson-device cpu --workers 8`.
Use separate output directories when comparing margins. The benchmark uses
`chunk_shape=(64, 384, 384)` and `poisson_tol=1e-4`. Pass those overrides
to `strong_poisson_preset` to use the same grid and tolerance in Python.

The standard run scores four fusion configurations per scroll. Add `--strong-anchor-only --screening-length 12` to evaluate the strong-grounding preset (`anchor_sigma=0.002`, `60` IRLS passes, `enable_octant_split=False`, `screening_length_cells=12`, `halo_cells=24`, `poisson_cg_iters=60`) in `strong_anchor_12/` — explored on `PHerc0139` (`37/37` wins, `0.4112 w`) and verified frozen (zero retuning) on `PHerc0800` (`6/6` wins, `0.1872 w`, CI `[-0.0190, -0.0048]`, `-29.4%` matched seam). Library defaults remain conservative (`anchor_sigma=0.20`, `enable_octant_split=False`, `enable_screened_poisson=False`). On CPU, `--workers N` lets up to N chunks compute concurrently while Zarr writes stay serial (default `1` worker).

Use `paired_vs_upstream_cut` for common finite points before connected-component selection, `matched_mid_z_seam` for shared foreground covered at the center and all six neighbors, and `segments` for each method's own coverage. The pooled ray score now includes adjacent and five-interval pairs. The branch audit requires foreground on both sides. The HF reader samples exported vertices at `4*i` on level 2. These changes intentionally affect reproduction of historical diagnostics.

#### Using a fused field in VC3D and spiral fitting

```bash
windsync import-fused --fused-zarr fused_v42.zarr --out-field fused.npz --stride 1
windsync export-zarr --field fused.npz --umbilicus umbilicus.json \
  --full-shape "$Z" "$Y" "$X" --levels 2,3,4,5 --out-zarr fused.ome.zarr
```

Set `Z Y X` to the full CT dimensions at level 0. The import reads the selected grid into memory. Use `--crop Z0 Z1 Y0 Y1 X0 X1` for half-open array bounds. A larger stride discards intervening vertices and holes without averaging. Positive weight includes global infill if enabled. The NPZ contains the untwisted potential and has no ray or curl defect atlas. In Python, use `WindingField.from_fused_zarr("fused_v42.zarr")` for direct import. Alternatively, pass `--windsync-field fused.npz` to [the spiral fitting adapter](scripts/run_fit_with_windsync.py).

- **Streaming VC3D OME-Zarr Pyramids (6 scrolls, `v4/` + `v3.0`, zero full download):** [`mevlanayalcin/vesuvius-windsync-scrolls`](https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls)
- **Key Limitations & Trade-Offs (stated plainly):**
  - **Strong-grounding preset provenance & conservative defaults:** The `Strong + l=12` preset (`P0 global + anchor_sigma=0.002 + 60 IRLS + split=False + Poisson l=12, halo=24`) was selected on `PHerc0139` (`37/37` paired wins, `0.4112 w` / `77.78%`) and validated **frozen (zero retuning)** on `PHerc0800` (`6/6` paired wins, `0.1872 w` / `95.26%`, 95% CI `[-0.0190, -0.0048]`, `-29.4%` matched seam). Conservative library defaults (`anchor_sigma=0.20`, `enable_octant_split=False`, `enable_screened_poisson=False`) remain unchanged for backward compatibility; without `Strong + l=12`, the default `sigma=0.20` unpolished fusion loses to upstream on dense `PHerc0800` (`0.2390` vs `0.1932 w`, `0/6` paired), and `enable_octant_split=True` over-splits `731/859` (`85%`) sparse `PHerc0139` tiles (`0.5584 w`, `14/37` wins).
  - **Screened Poisson ray-MAE & cross-chunk interface trade-off (`v4.2.0`):** Screened Poisson reduces matched mid-z seam `p95` below upstream on both scrolls (`-29.4%` on `PHerc0800`, `-10.8%` on `PHerc0139`) while keeping unit ray slope (`1.0017` / `0.9986`), at the cost of a small increase in adjacent-ray `k=1` MAE (`0.0199 -> 0.0301 w` on `PHerc0800`; `0.0232 -> 0.0347 w` on `PHerc0139`; unpolished `v42_strong_anchor` preserves `k=1 MAE = 0.0225 w` on both scrolls). With disjoint chunks (`margin=0`), cross-chunk interface discontinuities remained nonzero (`PHerc0139` `Strong + l=12` cut `p95`: `Z = 0.0060` vs `0.0020` controls, `Y = 0.0178` vs `0.0068`, `X = 0.0185` vs `0.0060`) — eliminated in `v4.3.0` via `chunk_blend_margin=16` (see Section 1).
  - **Wall-clock, memory & downstream ink scope (`v4.2.0` -> `v4.3.0`):** Controlled single-chunk EPYC profiling shows our optimized CPU fusion is **`3.42×` faster** (`7.49s -> 2.19s`, `tracemalloc 866 -> 554 MB` for `(64, 384, 384)` plain) and **`3.20×` faster with CPU Poisson** (`42.03s -> 13.14s`) at **`65.4%` lower peak memory (`4,311 -> 1,490 MB`**, bit-identical across all `554M` voxels). On 8-worker EPYC CPU, unanchored plain streaming fusion takes `12.8s` (`PHerc0800`) / `17.0s` (`PHerc0139`) fuse-only (`37.7s` / `51.5s` end-to-end including sync) vs `12.9s` / `17.6s` for upstream's dense in-memory stitcher, whereas full `Strong + l=12` (`sync 27.5s + fuse 145.2s = 172.7s` on `PHerc0800`; `39.4s + 203.1s = 242.5s` on `PHerc0139`) remains slower than single-pass dense stitching (`14.3–22.3 GB` full benchmark process RSS [`14,302.5 MB` on `PHerc0800`, `22,288.2 MB` on `PHerc0139`] because the harness holds all comparison arrays). *(Both CUDA GPU Poisson timings and downstream `PHerc0332` `fit_spiral.py` + `32 µm` `Dataset001_Ink` benchmarks have since been measured live in `v4.3.0`; see Section 1.)*
  - **Minor numerical changes vs `v4.1.0` & open scroll trade-offs:** `aniso_v4.py` now honours caller `FieldConfig` (`min_spacing`/`max_spacing`/`min_abs_trend`) and uses deterministic per-level pair permutation in Stage-2 refinement; `field.py` stores per-axis defect spacing for new anisotropic fields while preserving legacy lookup for saved fields (`v4.0.0` `5871c30d` and `v4.1.0` `e1d7c4a7` tags remain immutable). In `v4.1.0`, `B3/B4/B6` `beta`/`lambda` variants were compared on the evaluation segments rather than a held-out split, and Pure WSM v3 still underperforms existing full-rank `winding_inference_v2` on `PHerc0332` (`1.2413` vs `1.0222 w`; use Mode A1 `0.9414 / 0.9363 w`). On `v4.0` `PHerc0332` (`2` seeds), `pure` `f05_cens` dips `43.25% -> 41.96%` while jumps drop `-11.4%` (`5.170 -> 4.579 /1k`); on blind `PHerc0826` (`50/50` ray split, `0` segments), CT alignment improves `5.4×` (`51.85° -> 9.52°`) while held-out single-ray MAE moves `0.1253 -> 0.1483` (`origin_slope 0.9955 -> 0.9365`).

<details>
<summary>Full Release Highlights (`v4.2.0`, `v4.1.0`, `v4.0.0`, `v3.0`, `v2.0`)</summary>

- **`v4.2.0`** adds Hodge-grounded tile offsets, branch-aware fusion, optional splitting, screened Poisson smoothing and import of fused Zarr grids as `WindingField` objects. Aniso-CG now honors the caller's spacing and trend filters. New anisotropic fields store defect cell spacing per axis, while existing saved fields retain their original lookup convention. See Section 1 for the historical measurements and their limitations.

- **WSM v3 (`scrollprize/winding_surface_model_v3`) Bridge (`vesuvius_windsync/wsm_bridge.py`, `results/v4/wsm_v3_bridge_benchmark.json`):** Pure-PyTorch loader for ScrollPrize's Dec 18, 2026 Atlas v14 checkpoint (`winding_surface_model_v3.pt`, zero Triton/`dinovol_2`/`vc_reader` dependencies) that extracts strictly monotonic multi-directional `WindingStoreData` crossing rays from per-tile local phase `phi_192` + `band_p` (canceling arbitrary per-tile constant offsets $c_t$ without brittle global tile stitching) and accumulates sign-invariant 5-channel nematic orientation tensors `Q` into coarse neural sheet normals `(wsm_nrm, wsm_coh)`. Coupled with `Aniso-CG` + `SINA` (`solve_winding_field_from_wsm` / `windsync solve --wsm-normals-npz ... --force-aniso-cg`), pure WSM v3 with **zero legacy ray store** cuts `.tifxyz` reference-segment `SEG std` by **`-81.8%` (`5.5×` lower std)** on `PHerc0800` (`2.3289 -> 0.4239` wraps, `acc@0.5w 27.64% -> 77.40%`, `2.80×`, `s_theta = -1.0`, snapshot `58e98823`) and **`-56.3%` (`2.29×` lower std)** on `PHerc0139` (`1.6249 -> 0.7101` wraps, `acc@0.5w 22.85% -> 52.43%`, `2.29×`, `s_theta = +1.0`, snapshot `58e98823`), while drop-in WSM v3 neural normals improve `PHerc0332` (`51` human `slice_lines`, existing full-rank `winding_inference_v2`) by **`-7.9%`** (`med std 1.0222 -> 0.9414`, `7dd95f9f` rerun `0.9363` [`-8.4%`]; pure WSM v3 reaches `1.2413` / `1.2432` without `winding_inference_v2`). Existing `v4.0.0` defaults and tag (`5871c30d`) are untouched.
- **`v4.0` CT-Guided Scale-Invariant Sheet-Normal Alignment (SINA) & Rank-1 Anisotropic CG (`results/v4/`):** A P0 forensic audit of a candidate quadratic tangential-smoothing penalty (`v4.0-CG`: $\beta\|(I - nn^\top)\nabla W\|^2$) proved it is **radially scale-shrinking** ($\nabla W \cdot \nabla_{\mathbf{g}} \|(I - nn^\top)\nabla W\|^2 = 2\|(I - nn^\top)\nabla W\|^2 > 0$), empirically collapsing `PHercParis4` `rw_ols_slope` from `1.0236` (`v3.0`) to **`0.503`** (`s=-1`; `0.501` `s=+1`) at `beta=200` and **`0.209`** (`s=-1`; `0.206` `s=+1`) at `beta=1000`. In Stage 2, `v4.0` uses regularized **SINA** (`SINA_EPS` $\varepsilon = 10^{-8}$, smooth detached activity weight `SINA_ACTIVE_EPS = 4e-4`), whose angular factor is degree-`0` homogeneous as $\varepsilon \to 0$ and whose Stage-2 radial autograd derivative is strictly non-positive ($O(\varepsilon/\|\nabla W\|^2)$, never inward-shrinking): **`rw_ols_slope = 1.0189`** (`1.0184` production rerun), `rw_mae = 0.3926` (`0.3840` production rerun, vs `v3.0` `0.4201`), and `verified_patches_100226` `MAE 0.5073 -> 0.4610` (`-9.1%`). A frozen spectral **rank-1 ray-collinearity gate** (`rho_col_threshold = 0.99`) separates 3D ray stores (`0.9540`, `0.9751` research coarse grid; `0.9524`, `0.9749` production ST grid) from radial-only bundles (`0.9997–0.9998`) — an **`83×–230×`** (`105×–317×` on ST grid) distance-to-1 gap — activating Stage-1 Rank-1 Aniso-CG (`beta_rank1 = 5.0`, a light tangential prior breaking lateral degeneracy on rank-1 bundles with minor `-1.4%` to `-5.9%` held-out origin-slope shifts) only where ray geometry is rank-deficient (100% full-dataset `.tifxyz` `SEG std` drops **`3.6×–7.2×`**, `SEG acc@0.5w` jumps **`7.6×–9.1×`**). Across all 6 scrolls, CT sheet-normal misalignment — the objective optimized by SINA (an internal optimization check, not an independent validation metric) — lands at `5.15°–9.86°` on the frozen research exports published in Hugging Face `v4/` and `5.66°–10.22°` (`r = 0.99984–0.99998` vs exports, §4) on production `aniso_v4.py` reruns (`PHerc0800 10.16°`, `PHerc0826 10.22°`); on strictly blind `PHerc0826` (`50/50` ray split, zero reference `.tifxyz` segments), CT sheet-normal angle drops **`5.4×`** (`51.85° -> 9.52°`) while the only independent metrics (held-out single-ray probes) regress (`MAE 0.1253 -> 0.1483`, `acc@0.5w 97.13% -> 95.66%`, `origin_slope 0.9955 -> 0.9365`; §4). Downstream `PHercParis4` 3-seed `fit_spiral.py` lifts strict `verified_patches_100226` satisfied area to **`31.37%`** (Pure, `+3.29 pp` vs `v3.0`) / **`31.52%`** (`+Fibers`, `+3.03 pp` vs `v3.0`) and fixed full-turn `32 um` `Dataset001_Ink` foreground vs raw to **`2.530`** (**`+35.5%`**) / **`3.893 cm^2`** (**`+23.3%`**); `PHerc0332` fixed full-turn ink rises **`+89.6%`** vs raw (Pure) and `+4.3%` vs raw (WC21, within seed spread) with explicit `slice_lines`, `pooled_off_rate`, and per-seed `v3.0` trade-offs documented below.
- **Global 3D Field Integration & Auto-Chirality (`PHercParis4`, `--spiral-sense auto` -> `s_theta = -1.0`, CPU `213.2s`):** Turns single-ray probes (covering `1.78%–4.43%` of cross-ray human point pairs within `r <= 8..12` voxels) into dense **`99.76%` bounding-box domain coverage** (`16,230 / 16,269` human `relative_windings.json` pairs, **`73.07%` exact**, **`96.25%` within ±1 wrap**, **`MAE = 0.420`**, `r = 0.99858`), cuts pooled `985,074`-vertex `verified_patches_100226` MAE by **`-69.3%`** vs `s_theta = +1` (`1.653 -> 0.507` wraps, `+13.8 pp` within `0.50` from `47.61%` to `61.40%`, driven mainly by fixing the `2`-wrap/turn artifact on `193,297`-vertex multi-turn sheet `0000_low_band_final` [`19.6%` of vertices], alongside patch-level median std `0.349 -> 0.338` and mean patch within-0.50 `78.44% -> 79.24%`), lowers `same_windings` median deviation to **`0.200`** (`95.8% < 1.0`), reaches **`0.287 /1k`** fiber drift, and orders relative-pair MAE monotonically from **`0.358` (Q1)** to **`0.517` (Q4)** via the unsupervised interval-residual atlas.
- **Unified Downstream `fit_spiral.py` Benchmark (`PHercParis4`, 5 Arms × 3 Seeds):** Adding continuous 3D field supervision (`fibers_plus_windsync`) outperforms `fibers_plus_raw` by **`-41.8%`** on `relative_windings` MAE (`1.201 -> 0.699`), **`-62.4%`** on `same_windings` median deviation (`0.988 -> 0.371`), **`-42.0%`** on fiber drift (`1.020 -> 0.592 /1k`), **`-35.2%`** on `abs_winding` MAE (`0.594 -> 0.385`), and **`+76.0%`** on strict `verified_patches_100226` satisfied area (`16.19% -> 28.49%`; **`+224.4%` / `3.24×`** vs `fibers_only` at `8.78%`). **`windsync_field` alone** (no fibers) beats `fibers_plus_raw` on every evaluated metric (**`-36.0%`** RW MAE, **`-64.4%`** same-sheet, **`-20.9%`** fiber drift, **`+73.4%`** strict area `28.08%` vs `16.19%`).
- **Unseen Second Public Scroll Generalization (`PHerc0332`, `ACW`, `--spiral-sense auto` -> `s_theta = +1.0`):** On `PHerc0332` (`z=[1800, 4500)`), `auto` selects `s_theta = +1.0` (`c_harm = +0.687`, `31.8s` solve — matching ScrollPrize's horizontal `x -> -x` flip in `ACW` transforms), lifting pure winding-only `fit_spiral.py` slice-line accuracy **`3.89×`** (`f05_cens 11.13% -> 43.25%`), slice coverage `54.31% -> 99.36%`, and cutting sheet jumps `-53.2%`; added to a **multi-source `wc21` baseline** (`79,991` ROI-loaded / `79,971` evaluated ROI patches + `181,462` fibers + `209` seam-anchor PCLs, `input_use_tracks=false`), WindSync cuts slice sheet jumps **`-11.7%`** (`0.733 -> 0.647 /1k`) while improving slice accuracy, held-out anchor off-rate (`30.54% -> 30.14%`), and training patch satisfaction (`17.84% -> 18.28%`, area-weighted `12.94% -> 13.43%`).
- **`v3.0` Downstream `32 um` Ink Recovery, WSM Benchmark, `10.96B` encoded Level-2 bounding-box voxels & 4 Unseen Scrolls:** Unrolling full strips via [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) `render_tifxyz` and scoring with `Dataset001_Ink` (`ink-coverage-32um`; single-seed `seed=0` scores recorded prior to the renderer's full-turn sampling fix — see Section 8a) shows WindSync lifts foreground ink area **`+67.9%`** on `PHercParis4` Pure (`1.8588 -> 3.1205 cm^2`, text-line gaps `+32.5%`), **`+8.0%`** on `PHercParis4` +Fibers (`3.2824 -> 3.5456 cm^2`, line gaps `+24.3%`, column score **`+64.2%`**), and **`+98.3%`** on `PHerc0332` Pure (`0.3663 -> 0.7265 cm^2`, line gaps `+62.4%`), while on heavily patch-constrained `PHerc0332 WC21` column score improves **`+65.3%`** (`0.0594 -> 0.0982`) with raw ink area `-7.1%` (`1.0153 -> 0.9433 cm^2`). Evaluating ScrollPrize's local `winding_surface_model` (`atlas_joint_192_v4_step9000.pt`, `6/6` seeds per scroll on MI250X, `PHercParis4` and `PHerc0332` only) inside WindSync's whole-scroll field shows `2.209 cm^2` (`PHercParis4`) and `2.140 cm^2` (`PHerc0332`) grown area with `0.0074%` and `0.0079%` adjacent sheet jump rates. Finally, sparse dense-column evaluation on **4 additional unseen scrolls** (`PHerc0800`, `PHerc0211`, `PHerc0139`, `PHerc0826`) reaches **`89.17%–97.08%`** held-out probe ray-split interval accuracy (`MAE = 0.1508–0.3370`; note probe-only reference segment `acc@0.5w` is `2.50%–3.89%` — see Section 8c) and exports **`10.96 billion`** `uint16` Level-2 OME-NGFF 0.4 Zarr v2 nonzero winding voxels including bounding-box infill across all 6 scrolls (published on Hugging Face at [`mevlanayalcin/vesuvius-windsync-scrolls`](https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls)).

</details>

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

### 8. v3.0 Release: Unrolled `32 um` Ink Recovery, WSM Benchmark, VC3D OME-Zarr Pyramid & 4 Unseen Scrolls

All v3.0 outputs, VC3D-streamable sparse OME-Zarr v2 pyramids (`uint16`, `scale=1/256`, `0` = invalid background, levels `2..5`), coarse 3D `defect_atlas.zarr` volumes, purified `WindingInferenceStore` shards, and VC3D `PointCollections` are publicly released on Hugging Face at [**`mevlanayalcin/vesuvius-windsync-scrolls`**](https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls) (`7,907` artifact files + `README.md` + `.gitattributes` = `7,909` Hub files, `14.8 GB`, anonymous `zarr.open` streaming verified).

**What the voxel count measures.** The Level-2 counts include every nonzero encoded voxel (`uint16 > 0`) in the solver's rectangular bounding box inside `z_band`, including harmonic infill. They do not measure papyrus volume or direct probe coverage. On the separate coarse solver grid, probes occupy `1,075,004 / 2,916,144` cells (`36.9%`).

| Scroll | Coarse cells with probes / total | Occupancy |
| --- | ---: | ---: |
| PHercParis4 | 572,143 / 1,610,532 | 35.5% |
| PHerc0332 | 40,924 / 104,000 | 39.4% |
| PHerc0800 | 187,061 / 467,495 | 40.0% |
| PHerc0211 | 82,049 / 222,518 | 36.9% |
| PHerc0139 | 94,447 / 224,775 | 42.0% |
| PHerc0826 | 98,380 / 286,824 | 34.3% |

#### 8a. Controlled `32 um` Papyrus Ink & `9.6 um` Unrolled Surface Recovery (`results/v3_ink_surfaces_summary.json`)
Each controlled `seed=0` baseline vs WindSync pair is unrolled across scroll-specific winding ranges (`20:42` on PHercParis4 with crop `w026-032`, `16:36` on PHerc0332 with crop `w022-028`) at native `9.6 um` `.tifxyz` resolution, downsampled `3.33x` to `32 um`, and scored with ScrollPrize's 3-fold nnU-Net `Dataset001_Ink` ensemble (`scripts/eval_ink_and_surfaces.py`, using `ink_metrics/metrics.json` line/column regularity detectors):

**Reproducing the v3 measurements.** The stored scores below predate the full-turn sampling fix. The updated renderer measures arc length through the start of the next winding and excludes that shared endpoint from the output. The inverse arc map uses 512 intervals per turn and monotone cubic interpolation (linear for coincident nodes) to reduce spacing variation on curved sheets. Strip widths can change. For a new comparison, render both arms into fresh output directories without `--reuse-renders` or `--skip-if-done`. The effect on real ink and readability scores is still unmeasured.

| Controlled Pair (`seed=0`, `z`-matched) | Unrolled Surface Area (`cm^2`) | Detected Ink Area (`cm^2`) ↑ | Detected Line Gaps ↑ | Line Score (`overall_line_score`) | Detected Columns | Column Score (`overall_column_score`) ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| **`PHercParis4` Pure (`raw -> windsync_field`)** | `672.59 -> 652.50` (`-3.0%`) | `1.8588 -> 3.1205` (**`+67.9%`**) | `570 -> 755` (**`+32.5%`**) | `0.4920 -> 0.4575` (`-7.0%`) | `48 -> 41` | `0.0628 -> 0.0700` (`+11.5%`) |
| **`PHercParis4` +Fibers (`fibers_plus_raw -> fibers_plus_windsync`)** | `719.58 -> 714.80` (`-0.7%`) | `3.2824 -> 3.5456` (**`+8.0%`**) | `668 -> 830` (**`+24.3%`**) | `0.4699 -> 0.4724` (`+0.5%`) | `36 -> 44` (`+22.2%`) | `0.0643 -> 0.1055` (**`+64.2%`**) |
| **`PHerc0332` Pure (`pure_raw -> pure_ws`)** | `172.54 -> 176.42` (`+2.2%`) | `0.3663 -> 0.7265` (**`+98.3%`**) | `170 -> 276` (**`+62.4%`**) | `0.6125 -> 0.6396` (`+4.4%`) | `27 -> 42` (`+55.6%`) | `0.0531 -> 0.0126` (`-76.2%`) |
| **`PHerc0332` WC21 (`wc21_raw -> wc21_ws`)** | `196.88 -> 197.12` (`+0.1%`) | `1.0153 -> 0.9433` (`-7.1%`) | `204 -> 173` (`-15.2%`) | `0.6134 -> 0.5225` (`-14.8%`) | `31 -> 30` | `0.0594 -> 0.0982` (**`+65.3%`**) |

**Detected ink as a fraction of unrolled area.** Each comparison uses the same scroll, winding range, z range and pixel size. Relative changes use unrounded JSON values. The detector measures foreground at a 0.5 threshold. Readable text recovery remains unverified.

| Pair (seed 0) | Baseline | WindSync | Relative change |
| --- | ---: | ---: | ---: |
| PHercParis4 Pure | 0.2764% | 0.4782% | +73.04% |
| PHercParis4 +Fibers | 0.4562% | 0.4960% | +8.74% |
| PHerc0332 Pure | 0.2123% | 0.4118% | +93.99% |
| PHerc0332 WC21 | 0.5157% | 0.4786% | −7.20% |

Only the +Fibers pair improves both regularity scores and foreground fraction. The large PHerc0332 Pure foreground gain coincides with a lower column score. WC21 shows the reverse tradeoff. Each arm uses a single seed.

#### 8b. WSM Grown Patch Consistency in WindSync Field (`atlas_joint_192_v4_step9000.pt`) & Whole-Scroll OME-Zarr (`results/v3_wsm_comparison.json`)
Evaluates grown `192^3` WSM patches (`6/6` seeds on `PHercParis4` and `PHerc0332` only, `radius_tiles=4`, `max_tiles=81`, `MI250X` GPU) inside WindSync's global field (no two-method comparison of independent tracers) via `scripts/eval_winding_surface_model.py`, alongside full-band `windsync export-zarr` OME-Zarr v2 pyramid coverage (`levels 2..5`):

| Scroll | WSM Grown Area (`6/6` Seeds, GPU) | WSM Mean Runtime / Seed | WSM Accepted / Total Tiles | WSM Median Winding Std (WindSync Field) | WSM Adjacent Jump Rate (`>0.5w`) ↓ | WindSync VC3D Level-2 Nonzero Bounding-Box Voxels (`uint16`) |
| --- | --- | --- | --- | --- | --- | --- |
| **`PHercParis4`** (`z_band=[7232, 17792)`) | `2.209 cm^2` (`0.368 / seed`) | `203.7s` | `481 / 497` | `0.407` wraps | **`0.0074%`** (`7.39e-5`) | **`6,432,774,480`** (`3,549` chunks, `5.3G`) |
| **`PHerc0332`** (`z_band=[1792, 4608)`) | `2.140 cm^2` (`0.357 / seed`) | `196.8s` | `476 / 501` | `0.606` wraps | **`0.0079%`** (`7.89e-5`) | **`359,480,000`** (`288` chunks, `382M`) |

The six runs per scroll returned 481 accepted and 16 rejected tile records on PHercParis4, and 476 accepted and 25 rejected on PHerc0332. The denominators include both outcomes. The growth setting `max_tiles=81` does not describe the number of records returned per seed. The local `192^3` patches show `>99.99%` adjacent-edge continuity in the WindSync field. This local measure cannot establish global sheet correctness. The two scrolls account for `6.79 billion` nonzero Level-2 bounding-box voxels (`10.96 billion` across all 6 scrolls).

- **Cross-scroll OME-Zarr & `WindingInferenceStore` verification:** All 6 staged `purified_winding_inference/` stores pass runtime `WindingInferenceStore(..., verify=True)`, `sample_adjacent(256)`, and `sample_relative(256, 1, 10)` reads (`22.67M`, `1.20M`, `117.00M`, `52.89M`, `57.42M`, `43.84M` crossings) and `PointCollections` schema validation (`vc_pointcollections_json_version == "1"`, `n_nan=0`, `n_above_q50=0`); all 6 `vc3d_winding.ome.zarr` pyramids (`levels 2..5` populated, `0..1` empty) have `"complete": true` and pass runtime `zarr.open` mid-slice reads (OME-Zarr pyramids are schema-checked against `ScrollPrize/villa` metadata and have not been runtime-loaded inside the C++ VC3D desktop GUI). Derived scroll outputs on Hugging Face carry upstream `CC BY-NC 4.0` attribution (`EduceLab` / `Vesuvius Challenge` / `ScrollPrize`).

#### 8c. Unseen Multi-Scroll Generalization Across 4 Additional Public Scrolls (`results/v3_multiscroll_eval.json`)
Without any hyperparameter changes (`scripts/run_multiscroll_eval.py`, dense column sampling `--column-step 6 --fg-threshold 40.0` over `2,048`-slice Z bands), `vesuvius-windsync` generalizes to 4 completely unseen scrolls using only public `winding_surface_model` probes and `umbilicus.json`:

| Unseen Scroll | Volume Shape `(Z, Y, X)` | Z Band Evaluated | `--spiral-sense auto` (`c_harm`) | Rays / Crossings | Held-Out Ray-Split MAE ↓ | Held-Out Acc (`@0.25w` / `@0.50w`) ↑ | Segment Eval (WindSync `std` in windings & `acc@0.5w` vs Unregistered 1-NN) | VC3D L2 Nonzero Bounding-Box Voxels (`uint16`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`PHerc0800`** | `[24298, 9867, 9867]` | `[10752, 12800)` | `CW` (`s=-1`, `-2.1388`) | `6,955,827` / `121,747,345` | `0.2353` (`med 0.1027`) | `80.23%` / **`92.49%`** | `6` segs: `8.39` (`acc@0.5w 3.65%`, `0.25w 1.91%`; 1-NN `15.82`, curl `0.784`) | `1,628,193,280` |
| **`PHerc0211`** | `[19416, 7948, 7948]` | `[7424, 9472)` | `ACW` (`s=+1`, `+0.6462`) | `3,110,898` / `54,624,561` | `0.2074` (`med 0.0860`) | `85.81%` / **`94.63%`** | `1` seg: `11.96` (`acc@0.5w 3.89%`, `0.25w 1.92%`; 1-NN `24.95`, curl `0.670`) | `768,844,288` |
| **`PHerc0139`** | `[20974, 6621, 6621]` | `[4096, 6144)` | `ACW` (`s=+1`, `+1.4835`) | `3,515,776` / `58,118,986` | `0.1508` (`med 0.0768`) | `90.37%` / **`97.08%`** | `16` segs: `10.74` (`acc@0.5w 2.50%`, `0.25w 1.25%`; 1-NN `32.09`, curl `0.695`) | `777,208,320` |
| **`PHerc0826`** | `[16920, 8169, 8169]` | `[8192, 10240)` | `ACW` (`s=+1`, `+2.7481`) | `4,210,217` / `47,182,536` | `0.3370` (`med 0.0948`) | `79.23%` / **`89.17%`** | Blind unsupervised (`0` segs in band) | `993,821,184` |

*(Segment evaluation unwraps WindSync across public `.tifxyz` segments inside `z_band` and reports median within-segment `std` in windings alongside `acc@0.5w`/`acc@0.25w` (`3.65%/1.91%`, `3.89%/1.92%`, `2.50%/1.25%`), reflecting global drift / multi-turn extent relative to reference segments when solved solely from raw probes; the `1-NN` baseline [`cKDTree.query(..., distance_upper_bound=24.0)`] looks up unregistered raw discrete crossings with `96.6%–98.9%` jump rate; `PHerc0826` has no reference segments inside `[8192, 10240)` and runs purely blind.)*

---

## What's New in v4.0.0 — CT-Guided Scale-Invariant Sheet-Normal Alignment (SINA) & Rank-1 Anisotropic CG

`v4.0` keeps every `v1`/`v2`/`v3` solver path and historical benchmark intact (Sections 1–8 above are unchanged) and introduces an optional CT-guided solver (`--ct-zarr`) built from a P0 forensic discovery: naive quadratic tangential smoothing causes radial scale collapse, whereas Euler-homogeneous **SINA** plus a spectral **rank-1 collinearity gate** fixes radial-only drift with zero post-hoc rescaling and zero per-scroll tuning.

### 1. The P0 Forensic Discovery: Why Naive Tangential Smoothing Shrinks the Field

During P0 development, we audited a candidate anisotropic quadratic penalty (`v4.0-CG`) that penalizes the tangential component of $\nabla W$ orthogonal to the local CT sheet normal $n$:

$$\mathcal{L}_{\text{quad}} = \beta\,\big\|(I - nn^{\top})\,\nabla W\big\|^{2}.$$

Because $(I - nn^\top)$ is an orthogonal projector onto the sheet tangent plane, whenever noisy CT normals disagree slightly with $\nabla W$, the radial inner product of $\nabla W$ with the penalty's gradient with respect to $\mathbf{g} = \nabla W$ is strictly positive:

$$\nabla W \cdot \nabla_{\mathbf{g}} \big\|(I - nn^{\top})\nabla W\big\|^{2}
= 2\,\big\|(I - nn^{\top})\nabla W\big\|^{2} \;>\; 0 .$$

Gradient descent on $\mathcal{L}_{\text{quad}}$ therefore **always** exerts an inward radial shrinkage force on $\|\nabla W\|$, globally compressing the winding scale. The collapse grows monotonically with $\beta$, as confirmed on `PHercParis4` (`results/v4/p0_v4_forensic_results.json`, tested across both chirality signs `s=+1` / `s=-1`):

| `PHercParis4` arm | `rw_ols_slope` | `rw_mae` (wraps) | Verdict |
| --- | ---: | ---: | --- |
| `v3.0_shipped` (ray-only isotropic) | `1.0236` | `0.4201` | baseline |
| `v4.0-CG` `beta=200`, `s=+1` / `s=-1` | `0.5012` / `0.5034` | `4.8370` / `4.8159` | **killed** |
| `v4.0-CG` `beta=1000`, `s=+1` / `s=-1` | `0.2060` / `0.2088` | `7.7356` / `7.7056` | **killed** |
| **`v4.0` SINA `lam=0.25`** | **`1.0189`** | **`0.3926`** | **shipped** |

Slope collapses monotonically with `beta` (`1.0236 -> 0.503 -> 0.209`) while MAE inflates `11×–18×`. The failure is structural, not a hyperparameter issue.

### 2. Stage-2 SINA: Scale-Invariant Angular Alignment Without Inward Shrinkage

In Stage 2, `v4.0` replaces quadratic tangential smoothing with regularized **Scale-Invariant Sheet-Normal Alignment (SINA)** (`vesuvius_windsync/aniso_v4.py::_sina_penalty`, `SINA_EPS` $\varepsilon = 10^{-8}$, detached activity weight `SINA_ACTIVE_EPS` $\alpha_0 = 4 \times 10^{-4}$ to suppress zero-gradient air cells, normalized by $\max(\sum \operatorname{coh}, 1)$):

$$\mathcal{L}_{\text{SINA}}(\mathbf{g}) = \frac{\lambda_{\text{sina}}}{\max(\sum \operatorname{coh},\, 1)}\sum \operatorname{coh}\cdot a_{\text{det}}\cdot\left(1 - \frac{(n \cdot \mathbf{g})^{2}}{\|\mathbf{g}\|^{2} + \varepsilon}\right), \qquad a_{\text{det}} = \operatorname{stop\_grad}\!\left(\frac{\|\mathbf{g}\|^{2}}{\|\mathbf{g}\|^{2} + \alpha_0}\right), \qquad \mathbf{g} = \nabla W.$$

For unit $n$, the angular factor satisfies $1 - \frac{(n \cdot \mathbf{g})^2}{\|\mathbf{g}\|^2 + \varepsilon} = \frac{\|(I - nn^\top)\mathbf{g}\|^2 + \varepsilon}{\|\mathbf{g}\|^2 + \varepsilon}$. In the unregularized limit $\varepsilon = 0$ ($\|\mathbf{g}\| > 0$), this **angular factor** is homogeneous of degree `0` in $\mathbf{g}$ and minimized when $\mathbf{g} \parallel n$ (note the full forward loss is not degree-0 homogeneous due to the detached activity weight $a_{\text{det}}$ and clamped denominator). Holding detached $a_{\text{det}}$ fixed (matching PyTorch autograd and verified in `tests/test_v4_sina.py::test_sina_finite_eps_radial_derivative_nonpositive_and_bounded`), the exact Stage-2 radial derivative for finite $\varepsilon = 10^{-8}$ is:

$$\mathbf{g} \cdot \nabla_{\mathbf{g}} \mathcal{L}_{\text{SINA}} = \frac{-2\,\lambda_{\text{sina}}}{\max(\sum \operatorname{coh},\, 1)}\sum \operatorname{coh}\cdot a_{\text{det}}\cdot\frac{\varepsilon\,(n \cdot \mathbf{g})^{2}}{(\|\mathbf{g}\|^{2} + \varepsilon)^{2}} \;\le\; 0 .$$

Unlike the strictly positive inward-shrinking force of $\mathcal{L}_{\text{quad}}$, Stage-2 SINA's radial autograd component is strictly **non-positive** (weakly anti-shrinking) and $O(\varepsilon / \|\mathbf{g}\|^2)$ (at typical $\|\nabla W\| \approx 0.05$, $\varepsilon / \|\mathbf{g}\|^2 \approx 4 \times 10^{-6}$). On `PHercParis4` (3D ray store, where Stage 1 uses isotropic Hodge-Poisson and only Stage 2 applies CT guidance), `v4.0` preserves near-unit slope (`rw_ols_slope = 1.0189`) while cutting `rw_mae` by `-6.5%` (`0.4201 -> 0.3926`) and `verified_patches_100226` vertex MAE by `-9.1%` (`0.5073 -> 0.4610`, median patch std `0.3382 -> 0.2894`, `-14.4%`). On radial-only bundles (`PHerc0139`/`0211`), Stage-1 Rank-1 Aniso-CG (`beta_rank1 = 5.0`, §3) + Stage-2 SINA trades `-1.4%` in held-out origin slope (`1.0031 -> 0.9887` and `0.9947 -> 0.9812`) while avoiding the severe `v4.0-CG` (`beta=200`) collapse and lifting `.tifxyz` segment accuracy `8×–9×` (`results/v4/p0_v4_forensic_results.json`, `results/v4/p0_v4_final_gate_results.json`):

| Scroll (50/50 ray split) | Arm | Held-out ray `acc@0.5w` ↑ | Held-out origin slope | `.tifxyz` SEG `acc@0.5w` ↑ | `.tifxyz` SEG `std` ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| `PHerc0139` | `v3.0_50pct_split` | `98.97%` | `1.0031` | `2.45%` | `11.008` |
| `PHerc0139` | `v4.0-CG` `beta=200` (killed) | `38.54%` | `0.4564` | — | — |
| `PHerc0139` | **`v4.0` SINA `lam=0.25`** | **`99.58%`** | **`0.9887`** | **`22.14%`** (`9.0×`) | **`1.719`** (`6.4×`) |
| `PHerc0211` | `v3.0_50pct_split` | `98.27%` | `0.9947` | `3.89%` | `12.206` |
| `PHerc0211` | `v4.0-CG` `beta=200` (killed) | `71.69%` | `0.6075` | — | — |
| `PHerc0211` | **`v4.0` SINA `lam=0.25`** | **`98.51%`** | **`0.9812`** | **`31.63%`** (`8.1×`) | **`1.638`** (`7.5×`) |

### 3. Spectral Rank-1 Collinearity Gate, Stage-1 Aniso-CG Operator & Frozen Hyperparameters

Stage-1 Rank-1 Aniso-CG (`vesuvius_windsync/aniso_v4.py::solve_fullrank_aniso_cg`, `beta_rank1 = 5.0`) is only needed when input ray crossings are effectively rank-1 (e.g. radial-only ray bundles that cannot constrain lateral sheet orientation). `v4.0` measures the median spectral collinearity $\rho_{\text{col}} = \lambda_1 / \operatorname{tr}(\Sigma)$ of the **ray-crossing direction tensor** $\Sigma$ over occupied coarse cells, and activates Stage-1 Rank-1 Aniso-CG solely when $\rho_{\text{col}} \ge 0.99$; otherwise Stage 1 runs the standard `v3.0` isotropic Hodge-Poisson solver.

When active ($\rho_{\text{col}} \ge 0.99$), Stage-1 Rank-1 Aniso-CG solves the SPD matrix-free cell-centered system:

$$M_{\text{phys}}(c) = w_c\,A_{\text{ray}}(c) + \beta_{\text{rank1}}\,\operatorname{coh}(c)\,(I - n_c n_c^\top) + \varepsilon_{\text{fill}}\,I, \qquad \beta_{\text{rank1}} = 5.0,\;\varepsilon_{\text{fill}} = 0.05,$$

with right-hand side $w_c \mathbf{b}_{\text{ray}}(c) - M_{\text{data}}(c)\mathbf{g}_\theta(c)$ and zero post-hoc rescaling. Unlike Stage-2 SINA, this Stage-1 initializer intentionally includes a light ($\beta_{\text{rank1}} = 5.0$, `40×–200×` smaller than the killed `beta = 200–1000` `v4.0-CG` sweeps) quadratic tangential prior to resolve the lateral nullspace of radial-only bundles before Stage-2 SINA refines the multi-resolution field — which accounts for the modest `-1.4%` (`PHerc0139`/`0211`) to `-5.9%` (`PHerc0826`) held-out origin-slope reductions observed specifically on rank-1 scrolls.

| Scroll | Storage class | `rho_col_p50` | Rank-1 branch | `1 - rho_col` |
| --- | --- | ---: | :---: | ---: |
| `PHercParis4` | 3D ray store | `0.9540` | off | `4.60e-2` |
| `PHerc0332` | 3D ray store | `0.9751` | off | `2.49e-2` |
| `PHerc0139` | radial-only bundle | `0.9997` | on | `3.0e-4` |
| `PHerc0211` | radial-only bundle | `0.9997` | on | `3.0e-4` |
| `PHerc0800` | radial-only bundle | `0.9998` | on | `2.0e-4` |
| `PHerc0826` | radial-only bundle | `0.9998` | on | `2.0e-4` |

The gate separates the two ray-geometry classes by **`83×–230×`** in distance-to-1 (`2.49e-2` to `4.60e-2` vs `2.0e-4` to `3.0e-4`), with the frozen threshold `0.99` sitting cleanly between them. Frozen hyperparameters are identical across all 6 scrolls (`results/v4/v4_6scrolls_summary.json::frozen_params`):

| Parameter | Value | Role |
| --- | ---: | --- |
| `lam_sina` | `0.25` | Stage-2 SINA rotational alignment weight |
| `beta_rank1` | `5.0` | Stage-1 Rank-1 Aniso-CG weight (active only when `rho_col >= 0.99`) |
| `rho_col_threshold` | `0.99` | Frozen spectral ray-collinearity gate |

**Auto-Chirality (Ray Hodge Primary, CT-Hodge Fallback).** Stage-1 chirality uses the ray-derived Helmholtz–Hodge harmonic circulation `c_harm_ray` whenever `|c_harm_ray| >= RAY_ONLY_HODGE_FLOOR` (`0.25`), falling back to the CT structure-tensor Hodge completion `c_harm_st_hodge` only if `|c_harm_ray| < 0.25` and `|c_harm_st_hodge| >= ST_HODGE_FLOOR` (`0.20`). On all six scrolls, `|c_harm_ray|` exceeds `0.25` (`PHercParis4` `-0.5681 -> -1.0`; `PHerc0332` `+0.6868 -> +1.0`; `PHerc0139` `+1.5117 -> +1.0`; `PHerc0211` `+0.8181 -> +1.0`; `PHerc0800` `-2.5252 -> -1.0`; `PHerc0826` `+2.9940 -> +1.0`), so the primary ray-Hodge branch resolved every scroll directly without invoking the fallback. Note explicitly that `c_harm_st_hodge` disagreed in sign with `c_harm_ray` on `PHerc0332` (`+0.6868` vs `-0.7294`) and `PHerc0826` (`+2.9940` vs `-0.4682` full / `+3.2133` vs `-0.2647` 50/50 split), so the CT-Hodge fallback path remains unvalidated on real scrolls with opposite-sign CT completions.

### 4. Exact Six-Scroll `v4.0` Summary (`results/v4/v4_6scrolls_summary.json` & Production Rerun `results/v4/v4_6scroll_production_rerun.json`)

**Provenance Disclosure (Research Export vs Production Package Rerun):** The released Hugging Face `v4/` OME-Zarr pyramids, `results/v4/v4_6scrolls_summary.json` below, and the downstream `fit_spiral.py` checkpoints in §5–§6 were generated by the frozen `v4.0` research solver (binary SINA activity mask `||∇W||² > 1e-4`, `lam_sina=0.25, beta_rank1=5.0, rho_col_threshold=0.99`) and then ported into the production package `vesuvius_windsync/aniso_v4.py` (which uses the smooth detached activity weight `||∇W||² / (||∇W||² + 4e-4)`, adds the 3D axial umbilicus derivative `gth[0]`, Stage-2 remainder/empty-batch handling, and compatible discrete plaquette curl). The second table below reports a full 6/6 GPU rerun of the packaged `vesuvius_windsync.aniso_v4.solve_winding_field_v4` directly against the released fields (`n = 50,000` interior 3D points per scroll).

| Scroll (Frozen Research Export) | Storage class | `rho_col_p50` | Rank-1 | `s_theta` | CT sheet-normal median angle ↓ | `p75` angle | Median SEG `std` (wraps) ↓ | SEG `acc@0.5w` ↑ | Solve time |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHercParis4` | 3D ray store | `0.9540` | off | `-1.0` | **`5.15°`** | `7.79°` | *(`verified_patches` slate)* | — | `206.79 s` |
| `PHerc0332` | 3D ray store | `0.9751` | off | `+1.0` | **`6.03°`** | `9.03°` | *(`slice_lines` slate)* | — | `10.79 s` |
| `PHerc0139` | radial-only | `0.9997` | on | `+1.0` | **`6.19°`** | `9.54°` | `1.6249` (`16` segs) | `22.85%` | `187.12 s` |
| `PHerc0211` | radial-only | `0.9997` | on | `+1.0` | **`7.52°`** | `11.67°` | `1.6641` (`1` seg) | `31.87%` | `185.50 s` |
| `PHerc0800` | radial-only | `0.9998` | on | `-1.0` | **`9.78°`** | `15.02°` | `2.3289` (`6` segs) | `27.64%` | `420.25 s` |
| `PHerc0826` | radial-only, **strictly blind** | `0.9998` | on | `+1.0` | **`9.86°`** | `15.54°` | *(`0` ref segs in band)* | — | `202.03 s` |

**Production `vesuvius_windsync/aniso_v4.py` 6-Scroll Rerun vs Released Exports (`results/v4/v4_6scroll_production_rerun.json`):**

| Scroll (Production Rerun) | `rho_col_p50` (ST grid) | Gate & `s_theta` | Field `corr` (`n=50k`) | `med` / `p95` diff (w) | CT angle (rerun vs export) | Benchmark delta (rerun vs export) |
| --- | ---: | :---: | ---: | ---: | ---: | --- |
| `PHercParis4` | `0.95240` | `poisson`, `-1.0` | `0.999969` | `0.088` / `0.415` | `5.66°` vs `5.58°`* | `rw_mae 0.3840` vs `0.3926` (`-2.2%`), `slope 1.0184` vs `1.0189` |
| `PHerc0332` | `0.97491` | `poisson`, `+1.0` | `0.999881` | `0.091` / `0.586` | `6.53°` vs `6.03°` | `s_theta=+1.0` match |
| `PHerc0139` | `0.99976` | `aniso_cg`, `+1.0` | `0.999982` | `0.073` / `0.328` | `6.41°` vs `6.19°` | `SEG std 1.6580` vs `1.6249`, `acc@0.5w 22.74%` vs `22.85%` |
| `PHerc0211` | `0.99977` | `aniso_cg`, `+1.0` | `0.999949` | `0.106` / `0.628` | `7.96°` vs `7.52°` | `SEG std 1.6775` vs `1.6641`, `acc@0.5w 30.62%` vs `31.87%` (`1` seg) |
| `PHerc0800` | `0.99985` | `aniso_cg`, `-1.0` | `0.999984` | `0.102` / `0.445` | `10.16°` vs `9.78°` | `SEG std 2.3253` vs `2.3289`, `acc@0.5w 27.74%` vs `27.64%` |
| `PHerc0826` | `0.99982` | `aniso_cg`, `+1.0` | `0.999837` | `0.130` / `0.732` | `10.22°` vs `9.86°` | blind (`0` ref segs) |

*\*Notes on production-rerun deltas: (1) Across all 6 scrolls, production reruns show `+0.08°` to `+0.50°` higher median CT angles (`PHerc0800 10.16°`, `PHerc0826 10.22°`) while improving `PHercParis4` `rw_mae` (`0.3926 -> 0.3840`) and `PHerc0800` `SEG std` (`2.3289 -> 2.3253`); candidate differences between the research export and packaged `aniso_v4.py` include the smooth detached activity weight (`||∇W||² / (||∇W||² + 4e-4)` vs binary `> 1e-4`), the 3D axial umbilicus derivative `gth[0]`, Stage-2 remainder-batch handling, and stochastic minibatch sampling (no separate ablation isolated individual contributions). (2) `PHercParis4` reports `5.58°` on the staged field inside the rerun harness vs `5.15°` in `v4_6scrolls_summary.json` solely because the cached `PHercParis4` `h=48` ST array spanned `[10560, 6288, 6240]` (multiples of `48`), whereas the rerun evaluated both fields against the Stage-1 `h=64` span `[10560, 6272, 6208]` (re-evaluating the staged field against `[10560, 6288, 6240]` reproduces `5.15°`, `p75 = 7.79°`, `n = 1,115,912` identically; for the other 5 scrolls `h=32` divides `64` cleanly so the spans match exactly). (3) Small `rho_col_p50` shifts (`0.9540 -> 0.9524`, `0.9751 -> 0.9749`) reflect binning rays on the ST cell grid vs the coarse Stage-1 grid; distance-to-1 gate separation remains `104.5×–317.3×` (production ST grid) vs `83.0×–230.0×` (research coarse grid).*

**Strictly Blind `PHerc0826` Unsealing — Full Disclosure (`results/v4/p1b_blind_0826_results.json` vs `v4_6scrolls_summary.json`):** `PHerc0826` has zero reference `.tifxyz` segments inside its `z` band (`[8192, 10240)`) and was unsealed once with the frozen hyperparameters (`lam_sina=0.25, beta_rank1=5.0, rho_col_threshold=0.99`). Two distinct protocols are reported:
- **50/50 held-out ray-split blind protocol (`p1b_blind_0826_results.json`):** `v4.0` reduces 3D CT sheet-normal misalignment **`5.4×`** (`51.85° -> 9.52°`, `p75 72.29° -> 15.04°`, `mean sin² 0.5822 -> 0.0667`, `8.7×` lower), while median gradient magnitude rises `+25%` (`0.0474 -> 0.0593`, avoiding the near-zero field collapse of `v4.0-CG` though not strictly constant). **Held-out single-ray probe regressions (disclosed explicitly):** coupling noisy radial-only rays laterally via Stage-1 Rank-1 Aniso-CG (`beta_rank1=5.0`) + Stage-2 SINA degrades fit to held-out single-ray probes on `PHerc0826`: `heldout_mae` moves `0.1253 -> 0.1483` (`+18.4%`), `heldout_k5_mae` `0.3290 -> 0.4552` (`+38.4%`), `heldout_acc_050w` `97.13% -> 95.66%` (`-1.47 pp`), `heldout_origin_slope` `0.9955 -> 0.9365` (`-5.9%`), `heldout_k5_origin_slope` `0.9972 -> 0.9458` (`-5.2%`), and `heldout_ols_slope` `1.2712 -> 0.7578`. Because `PHerc0826` lacks ground-truth `.tifxyz` sheets, verifying whether the `5.4×` CT alignment gain translates into sheet-level segment accuracy (as on `PHerc0139`/`0211`/`0800`, where origin slope moved `-1.4%` on `0139`/`0211`) requires future segment annotations.
- **100% full-dataset export (`v4_6scrolls_summary.json`):** Using all `4,210,217` rays in the full solve yields CT sheet-normal median angle **`9.86°`** (`p75 = 15.54°`), shown in the 6-scroll table above.

### 5. `PHercParis4` Paired 3-Seed Downstream A/B (`fit_spiral.py` + `verified_patches_100226`)

Both `v3.0` (`results/ab_rocm_v2/`) and `v4.0` (`results/v4/v4_ab_paris4/`) arms are 3-seed paired runs of the same `fit_spiral.py` protocol; `±` denotes sample std (`ddof=1`) across 3 seeds. Note `v4_ab_paris4/raw` re-runs match `ab_rocm_v2/raw` (`1.2016 ± 0.0066`, `12.15% ± 0.11%`). No `v3.0` fixed full-turn `32 um` ink render was run on `PHercParis4`, so the ink gains below are **vs raw**.

| `PHercParis4` arm (3 seeds) | `relative_windings` MAE ↓ | Strict `verified_patches_100226` satisfied area ↑ | Fixed full-turn `32 um` `Dataset001_Ink` (`cm^2`) ↑ |
| --- | ---: | ---: | ---: |
| `raw` (`ab_rocm_v2` / `v4_ab_paris4`) | `1.2025 ± 0.0072` / `1.2016 ± 0.0066` | `12.10% ± 0.10` / `12.15% ± 0.11` | `1.867 ± 0.164` |
| `v3.0` `windsync_field` | `0.7688 ± 0.0052` | `28.08% ± 0.19` | — |
| **`v4.0` `v4_field`** | **`0.7603 ± 0.0063`** | **`31.37% ± 0.32`** | **`2.530 ± 0.261`** (**`+35.5%`** vs raw) |
| `fibers_plus_raw` (`ab_rocm_v2` / `v4_ab_paris4`) | `1.2013 ± 0.0186` / `1.2011 ± 0.0159` | `16.19% ± 1.82` / `15.97% ± 1.70` | `3.157 ± 0.237` |
| `v3.0` `fibers_plus_windsync` | `0.6990 ± 0.0267` | `28.49% ± 1.39` | — |
| **`v4.0` `fibers_plus_v4`** | **`0.6908 ± 0.0291`** | **`31.52% ± 0.10`** | **`3.893 ± 0.093`** (**`+23.3%`** vs raw) |

Against the matching `v3.0` arm, `v4.0` improves `relative_windings` MAE on each paired seed (`-0.0085` mean Pure, `-0.0082` mean `+Fibers`; note the `+Fibers` mean delta is small relative to its `±0.029` seed std), while **strict `verified_patches_100226` satisfied area jumps well beyond seed variance**: **`+3.29 pp`** Pure (`28.08% -> 31.37%`) and **`+3.03 pp`** `+Fibers` (`28.49% -> 31.52%`, with seed std falling from `±1.39 pp` to `±0.10 pp`). On the fixed full-turn `32 um` `Dataset001_Ink` sampler (both arms rendered identically, `3/3` seeds non-overlapping), Pure recovers `1.867 -> 2.530 cm^2` (**`+35.5%` vs raw**, `fg_frac +39.1%`) and `+Fibers` recovers `3.157 -> 3.893 cm^2` (**`+23.3%` vs raw**, `line_gap_count 693.7 -> 904.7` **`+30.4%`**).

### 6. `PHerc0332` 2-Seed Downstream + Ink, With the Trade-Offs Stated Plainly

`PHerc0332` is the honest-counterexample scroll. Downstream geometry metrics (`f05_cens`, sheet jumps, held anchor `pooled_off_rate`) are 2-seed means (`s0, s1`) across all rows (`results/v4/v4_ab_0332/`, `results/pherc0332_track3_v2/`). In the fixed full-turn `32 um` ink column, `raw` and `v4.0` rows are **2-seed means (`s0, s1`)** (`results/v4/v3_0332_ink_s0/` + `results/v4/v4_ab_0332/`), whereas `v3.0` rows report the **`s0`-only single-seed reference** (`pure_ws_a1`, `wc21_ws_a1`; no `s1` fixed-turn `v3.0` render was run).

| `PHerc0332` arm (2 seeds) | `slice_lines` `f05_cens` ↑ | Sheet jumps `/1k` ↓ | Held Anchor `pooled_off_rate` ↓ | Fixed full-turn `32 um` ink (`cm^2`, per-seed `s0 / s1`) ↑ |
| --- | ---: | ---: | ---: | ---: |
| `pure` `raw` | `11.13%` | `11.050` | `92.91%` | `0.407` (`0.3728 / 0.4421`) |
| `pure` `v3.0` | **`43.25%`** | `5.170` | `96.92%` | `0.725` *(s0 only: `0.7246`)* |
| **`pure` `v4.0`** | `41.96%` | **`4.579`** (**`-11.4%`** vs `v3.0`) | `97.46%` (`97.44% / 97.49%`) | **`0.772`** (**`+89.6%` vs raw**; `0.8212 / 0.7236`) |
| `wc21` `raw` | `78.39%` | `0.733` | `30.54%` | `0.991` (`0.9692 / 1.0133`) |
| `wc21` `v3.0` | **`78.71%`** | **`0.647`** | `30.14%` | `1.017` *(s0 only: `1.0165`)* |
| **`wc21` `v4.0`** | `78.40%` | `0.690` | **`29.97%`** (`29.80% / 30.14%`) | `1.033` (`+4.3%` vs raw, within seed spread; `0.9508 / 1.1161`) |

**Where `v4.0` wins (vs raw and vs `v3.0`):** sheet jumps fall `-11.4%` versus `v3.0` on `pure` (`5.170 -> 4.579 /1k`, `-58.6%` vs raw), `wc21` held-out anchor `pooled_off_rate` inches down (`30.54% -> 30.14% -> 29.97%`), and fixed full-turn `32 um` ink area rises **`+89.6%` vs raw** on Pure (`gaps 197.5 -> 276.0` `+39.7%`, `col_score 0.0403 -> 0.1085` `2.69×`) and `+4.3%` vs raw on WC21 (within the `0.165 cm^2` seed spread). On like-for-like `s0` ink comparison against `v3.0` (`s0` only), `pure_v4 s0` (`0.8212`) exceeds `pure_v3 s0` (`0.7246`) while `pure_v4 s1` (`0.7236`) matches it, and on `wc21` the `s0` order reverses (`wc21_v4 s0 0.9508 < wc21_raw s0 0.9692 < wc21_v3 s0 1.0165`); therefore we make no claim that `v4.0` outperforms `v3.0` on `PHerc0332` ink.

**Where `v3.0` was slightly higher, stated without softening:** on `pure`, `f05_cens` is **`43.25%` (`v3.0`) vs `41.96%` (`v4.0`)** — a `-1.29 pp` regression (still `3.77×` raw `11.13%`) — and held-out anchor `pooled_off_rate` regresses `+0.54 pp` (`96.92% -> 97.46%`; both lack anchor/patch supervision). On standalone `PHerc0332` (`results/v4/p1b_0332_and_blind_0826_results.json`), 51 `slice_lines` median std moves `0.8936 -> 1.0222` on 38.4 um CT and 119-fiber anchor `mae` moves `0.6125 -> 0.6191` while anchor `median_abs` improves `0.4838 -> 0.4807`, `off_025_rate 72.26% -> 72.00%`, `median_slope 1.0261 -> 1.0155`, and 50/50 held-out rays improve across all non-degenerate metrics (`MAE 0.1195 -> 0.1176`, `acc@0.5w 99.27% -> 99.32%`, `origin_slope 0.9935 -> 0.9979`, `k5_origin_slope 0.9936 -> 0.9982`; note `heldout_ols_slope: 0.0` in that JSON is degenerate because all adjacent `PHerc0332` ray crossings have constant $\Delta w = 1.0$, giving zero denominator variance $\operatorname{Var}(\Delta w) = 0$). On `wc21`, `v4.0`'s `0.690 /1k` jump rate improves on raw (`0.733`) but sits slightly above `v3.0` (`0.647`). We keep the frozen hyperparameters (`lam_sina=0.25, beta_rank1=5.0, rho_col=0.99`) untouched across all 6 scrolls rather than per-scroll tuning.

### 7. `v4.0` Figures

Generated by `scripts/generate_v4_figures.py` from the frozen `results/v4/*.json` artifacts; every scalar in each panel is loaded at run time, no metric is hardcoded.

| Scale-Collapse Forensics, Rank-1 Gate & CT Alignment | Unseen-Scroll Segments, Paired Downstream, Trade-Off |
| :---: | :---: |
| ![v4 Scale Collapse Forensics](assets/v4_scale_collapse_forensics.png) | ![v4 6-Scroll Aniso Comparison](assets/v4_6scroll_aniso_comparison.png) |

| Unseen-Scroll CT vs `v3.0` Phase vs `v4.0` SINA Phase (`4x3`) |
| :---: |
| ![v4 Unseen Phase Alignment Gallery](assets/v4_unseen_phase_alignment_gallery.png) |

- `v4_scale_collapse_forensics.png` — (a) slope/MAE across `v3.0`, killed `beta=200`/`beta=1000` and SINA; (b) radial-only held-out accuracy and origin slope; (c) `rho_col` across all 6 scrolls with the frozen `0.99` gate; (d) 6-scroll CT sheet-normal alignment including the blind `51.85° -> 9.52°` hold-out.
- `v4_6scroll_aniso_comparison.png` — (a) unseen `.tifxyz` SEG `std` and `acc@0.5w` (`PHerc0139`/`PHerc0211`: paired `50%`-ray P0 split; `PHerc0800`: `100%`-ray full solve; unified `100%`-ray full-dataset scores are in Fig. 3 and the table below); (b) paired 3-seed downstream MAE with strict patch dots; (c) fixed full-turn `32 um` ink area with per-arm `n`; (d) honest `PHerc0332` trade-off bars.
- `v4_unseen_phase_alignment_gallery.png` — rows `PHerc0139`, `PHerc0211`, `PHerc0800`, `PHerc0826` (strictly blind); columns CT mid-slice, `v3.0` `cos(2*pi*W)`, `v4.0` SINA `cos(2*pi*W)`.

Unseen-scroll reference-segment improvement versus `v3.0` under one unified **100% full-dataset protocol** (`results/v3_multiscroll_eval.json` vs `results/v4/v4_6scrolls_summary.json`; note `PHerc0211` rests on `1` public reference segment):

| Unseen scroll (100% full-dataset solve) | Reference segments | SEG `std` `v3.0 -> v4.0` | Ratio ↓ | SEG `acc@0.5w` `v3.0 -> v4.0` | Ratio ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `PHerc0139` | `16` | `10.737 -> 1.625` | **`6.6×`** | `2.50% -> 22.85%` | **`9.1×`** |
| `PHerc0211` | `1` | `11.960 -> 1.664` | **`7.2×`** | `3.89% -> 31.87%` | **`8.2×`** |
| `PHerc0800` | `6` | `8.386 -> 2.329` | **`3.6×`** | `3.65% -> 27.64%` | **`7.6×`** |

*(Under the 50/50 held-out ray-split protocol in `results/v4/p0_v4_final_gate_results.json` — plotted in Figure 2a for `PHerc0139`/`0211` — the corresponding numbers are `PHerc0139`: `11.008 -> 1.719` [`6.4×`], `2.45% -> 22.14%` [`9.0×`]; `PHerc0211`: `12.206 -> 1.638` [`7.5×`], `3.89% -> 31.63%` [`8.1×`]; `PHerc0800`: `8.585 -> 2.296` [`3.7×`], `3.81% -> 27.96%` [`7.3×`].)*

---

## Visual Results

### v3.0 Figures (`scripts/generate_v3_figures.py`)

| `PHercParis4` CT XY, `9.6 um` Fiber Weave & `32 um` Ink Overlay | Controlled `32 um` Ink Metrics & Held-Out Generalization |
| :---: | :---: |
| ![v3 Papyrus Ink XY Comparison](assets/v3_papyrus_ink_xy_comparison.png) | ![v3 Ink Metrics Summary](assets/v3_ink_metrics_summary.png) |

| Local `winding_surface_model` Patches vs `10.96B` Encoded Bounding-Box Voxels | 4 Unseen Scrolls (`PHerc0800`, `PHerc0211`, `PHerc0139`, `PHerc0826`) |
| :---: | :---: |
| ![v3 WSM vs WindSync Comparison](assets/v3_wsm_vs_windsync_comparison.png) | ![v3 Multiscroll Gallery](assets/v3_multiscroll_gallery.png) |

### v2.0 Downstream & Unwrapping Benchmarks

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

### Solve a `v4.0` CT-Guided SINA Field

```bash
# CT-guided SINA + rank-1 Aniso-CG (`rho_col >= 0.99` arms the rank-1 branch automatically)
windsync solve \
  --winding-dir ./data/PHercParis4/winding_inference \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --ct-zarr ./data/PHercParis4/ct.zarr/3 \
  --ct-scale 2.0 \
  --ct-downsample 2 \
  --out-dir ./outputs/v4/phercparis4 \
  --spiral-sense auto \
  --lam-sina 0.25 \
  --beta-rank1 5.0 \
  --num-threads 32

# Stream the released v4.0 VC3D OME-Zarr winding field directly from Hugging Face
#   https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls
#   path: v4/<SCROLL>/winding_field_vc3d.ome.zarr  (levels 2..5, uint16, scale=1/256, 0 = invalid)
```

```python
import zarr  # streaming read, no local download required
store = zarr.open(
    "hf://datasets/mevlanayalcin/vesuvius-windsync-scrolls/v4/PHercParis4/winding_field_vc3d.ome.zarr",
    mode="r",
)
winding_l2 = store["2"]  # (z, y, x) uint16; decode: W = raw / winding_scale - winding_offset (0 = invalid)
```

| Scroll | Released `v4/<SCROLL>/winding_field_vc3d.ome.zarr` | Levels populated |
| --- | :---: | :---: |
| `PHercParis4` | `v4/PHercParis4/winding_field_vc3d.ome.zarr` | `2..5` |
| `PHerc0332` | `v4/PHerc0332/winding_field_vc3d.ome.zarr` | `2..5` |
| `PHerc0800` | `v4/PHerc0800/winding_field_vc3d.ome.zarr` | `2..5` |
| `PHerc0211` | `v4/PHerc0211/winding_field_vc3d.ome.zarr` | `2..5` |
| `PHerc0139` | `v4/PHerc0139/winding_field_vc3d.ome.zarr` | `2..5` |
| `PHerc0826` | `v4/PHerc0826/winding_field_vc3d.ome.zarr` | `2..5` |

*(All 6 scrolls populate levels `2..5` with `levels 0..1` empty, per `results/v4/v4_zarr_export_summary.json`.)*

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

### Export VC3D OME-Zarr Pyramids & Query 3D Coordinates

```bash
# Export sparse uint16 OME-Zarr v2 pyramid (levels 0..5, 0 = invalid) + coarse 3D defect atlas
windsync export-zarr \
  --field ./outputs/phercparis4/winding_field.npz \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --out-zarr ./outputs/phercparis4/vc3d_winding.ome.zarr \
  --full-shape 18946 8174 8174 \
  --levels 2,3,4,5 \
  --z-band 7232 17792 \
  --defect-zarr ./outputs/phercparis4/defect_atlas.zarr

# Query winding & defect values at 3D [z, y, x] points
windsync query \
  --field ./outputs/phercparis4/winding_field.npz \
  --umbilicus ./data/PHercParis4/umbilicus.json \
  --points-json ./points.json

# Reproduce v3.0 publication figures from frozen results/ JSONs + raw evaluation assets
python scripts/generate_v3_figures.py --results-dir results --raw-dir ./data/v3_raw --out-dir assets

# Reproduce v4.0 publication figures from the frozen results/v4 JSONs + CT/winding slice bundles
python scripts/generate_v4_figures.py \
  --results-dir results/v4 \
  --repo-results-dir results \
  --slices-dir ./data/v4_slices \
  --out-dir assets
```

---

## WSM v3 (`scrollprize/winding_surface_model_v3`) Bridge

`vesuvius_windsync/wsm_bridge.py` connects ScrollPrize's [`scrollprize/winding_surface_model_v3`](https://huggingface.co/scrollprize/winding_surface_model_v3) (`winding_surface_model_v3.pt`, Atlas v14 step `29000`, `324` EMA tensors) directly into `vesuvius-windsync` v4 with pure PyTorch (no Triton, `dinovol_2`, or `vc_reader` dependencies; runs on ROCm, CUDA, and CPU).

### Why WSM v3 + WindSync v4 Fit Together
WSM v3 predicts high-SNR local `192^3` fields — sheet probability `band_p`, 5-channel traceless orientation tensor `Q = n n^T - I/3`, and local continuous phase `phi_192` — where each tile carries an arbitrary constant offset $c_t$ and local $\mathbb{Z}_2$ sign $\pm 1$. Because `vesuvius-windsync` consumes only **relative** integer wrap increments along rays (`crossing_level[k] - crossing_level[0]`), $c_t$ cancels identically on every ray, tile sign is oriented radially outward (`orient_tile_phase_outward`) and globally verified by Helmholtz-Hodge auto-chirality + Stage-3 purification, and `Q` averages sign-invariantly across overlapping tiles into `(wsm_nrm, wsm_coh)` via closed-form Cardano eigendecomposition (`eigendecomp_q_3x3_numpy`).

**Important solver finding (`Aniso-CG` vs `stage1_poisson`):** Multi-directional WSM v3 cone rays reduce ray collinearity to `rho_col_p50 ≈ 0.82–0.83`, below `v4.0`'s default rank-1 threshold (`0.99`). Routing those oblique cone rays through Stage-1 `stage1_poisson` (`g_lw = sum(u_v) / sum(d_v)`, no tangential prior) underestimates $\|\nabla W\|$ by $\cos^2 \alpha$ (`PHerc0139` `seg_std = 3.0869` wraps; `PHerc0800` `2.0301`). Switching Stage 1 to exact directional least-squares `Aniso-CG` (`solve_winding_field_from_wsm` or `windsync solve --force-aniso-cg`, `rho_col_threshold = 1e-6`, which also applies the `β`-weighted tangential normal prior) at the same Stage-2 `λ=0.25` (`β=5`) cuts `seg_std` to `0.8247` (`3.74×` on `PHerc0139`) and `0.5815` (`3.49×` on `PHerc0800`); strengthening the prior (`β=25, λ=1.00`) further lowers `seg_std` to `0.7101` (`PHerc0139`) and `0.4239` (`PHerc0800`).

### Real-Scroll Head-to-Head Benchmark (`results/v4/wsm_v3_bridge_benchmark.json`)
All runs executed on LUMI-G AMD Instinct MI250X (`bf16` WSM v3 inference, `tile_size=192`, `stride=160`, `margin=16`, `ray_stride=24`, zero human labels as solver inputs, `--spiral-sense auto`; 3-scroll table below is the Dec 21, 2026 LUMI bridge snapshot `58e98823`, and full end-to-end parity with the exact committed `wsm_bridge.py` SHA256 `7dd95f9f` is verified on `PHerc0332` under `hardened_head_verification` in the same JSON):

| Scroll & Ground Truth | Method | Stage-1 Solver | `s_theta` | Primary Error ↓ | Acc `@0.5w` ↑ | CT Angle ↓ | WSM `Q` Angle ↓ | Solve Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PHerc0800`** (`8.64 µm` L0, 6 `.tifxyz` segs, `13,702` tiles, `10.03M` WSM rays) | `v4.0` baseline (old radial store + CT ST) | `aniso_cg` | `-1.0` | `2.3289 w` | `27.64%` | `9.78°` | `10.42°` | `399 s` |
| | Mode A (old store + WSM v3 `Q` normals) | `aniso_cg` | `-1.0` | `1.4390 w` (`-38.2%`) | `37.78%` | `9.56°` | `7.63°` | `387 s` |
| | Pure WSM v3 (`stage1_poisson`, ablation) | `stage1_poisson` | `-1.0` | `2.0301 w` | `20.33%` | `9.20°` | `6.90°` | `177 s` |
| | Pure WSM v3 + `Aniso-CG` (`β=5, λ=0.25`) | `aniso_cg` | `-1.0` | `0.5815 w` (`-75.0%`) | `66.21%` | `8.15°` | `5.15°` | `218 s` |
| | Pure WSM v3 + `Aniso-CG` (`β=10, λ=0.50`) | `aniso_cg` | `-1.0` | `0.4810 w` (`-79.3%`) | `72.85%` | `7.89°` | `4.81°` | `214 s` |
| | **Pure WSM v3 + `Aniso-CG` (`β=25, λ=1.00`, zero old store)** | **`aniso_cg`** | **`-1.0`** | **`0.4239 w` (`-81.8%`)** | **`77.40%` (`2.80×`)** | **`7.72°`** | **`4.58°`** | **`214 s`** |
| **`PHerc0139`** (`9.36 µm` L0, 16 `.tifxyz` segs, `6,875` tiles, `4.65M` WSM rays) | `v4.0` baseline (old radial store + CT ST) | `aniso_cg` | `+1.0` | `1.6249 w` | `22.85%` | `6.19°` | `6.26°` | `186 s` |
| | Mode A (old store + WSM v3 `Q` normals) | `aniso_cg` | `+1.0` | `1.2984 w` (`-20.1%`) | `36.38%` | `6.70°` | `5.55°` | `171 s` |
| | Pure WSM v3 (`stage1_poisson`, ablation) | `stage1_poisson` | `+1.0` | `3.0869 w` | `13.94%` | `7.89°` | `5.91°` | `86 s` |
| | Pure WSM v3 + `Aniso-CG` (`β=5, λ=0.25`) | `aniso_cg` | `+1.0` | `0.8247 w` (`-49.2%`) | `45.07%` | `6.55°` | `4.87°` | `112 s` |
| | Pure WSM v3 + `Aniso-CG` (`β=10, λ=0.50`) | `aniso_cg` | `+1.0` | `0.7590 w` (`-53.3%`) | `49.17%` | `6.30°` | `4.61°` | `102 s` |
| | **Pure WSM v3 + `Aniso-CG` (`β=25, λ=1.00`, zero old store)** | **`aniso_cg`** | **`+1.0`** | **`0.7101 w` (`-56.3%`)** | **`52.43%` (`2.29×`)** | **`6.16°`** | **`4.44°`** | **`137 s`** |
| **`PHerc0332`** (`9.60 µm` L2, 51 human `slice_lines`, `3,346` tiles, `2.38M` WSM rays) | `v4.0` baseline (existing full-rank `winding_inference_v2` + CT ST) | `stage1_poisson` | `+1.0` | `1.0222 w` | `44.36%` | `6.03°` | `6.59°` | `18 s` |
| | **Mode A1 (existing `winding_inference_v2` + WSM v3 `Q` normals)** | **`stage1_poisson`** | **`+1.0`** | **`0.9414 w` (`-7.9%`)** | **`48.23%` (`+3.87 pp`)** | `7.25°` | `6.33°` | **`22 s`** |
| | Pure WSM v3 + `Aniso-CG` (`β=25, λ=1.00`, zero old store) | `aniso_cg` | `+1.0` | `1.2413 w` | `36.65%` | `7.13°` | `5.56°` | `58 s` |

*Honest regime guidance:* Use **Pure WSM v3 + `Aniso-CG`** (`solve_winding_field_from_wsm`) when a scroll has no existing crossing store or only noisy rank-1 radial rays (`PHerc0800`, `PHerc0139`; an optional 2-pass re-solve on Stage-3 purified rays on `PHerc0139` shifts `seg_std` slightly `0.7101 -> 0.7082 w` at `acc@0.5w 52.40%`, recorded in `modeB6_2pass_purified`); use **Mode A drop-in WSM v3 normals** (`--wsm-normals-npz`) when a scroll already has a strong multi-directional crossing store (`PHerc0332` `winding_inference_v2`), where long-range multi-crossing rays still outperform `160^3`-tile short WSM rays (`0.9414` vs `1.2413` wraps).

*Hardened-HEAD real-scroll verification (`hardened_head_verification` in `results/v4/wsm_v3_bridge_benchmark.json`):* Re-running `PHerc0332` end-to-end on LUMI MI250X with the hardened `vesuvius_windsync/wsm_bridge.py` (`SHA256 7dd95f9f` printed by merge/eval job `24693606 COMPLETED` over the 8 shards written by inference job `24689649`) processed all `3,346` active tiles (`2,385,484` rays [`+0.13%`] / `11,951,224` crossings [`-0.13%`] vs `2,382,334` / `11,966,402` in `58e98823`). Relative to `58e98823`, `modeA1` improved in median std (`0.9414 -> 0.9363 w`, `-8.4%` vs `1.0222`, `acc@0.5w 48.22%`, `wsm_angle 6.09°`, `12.9s`) and `wsm_angle` tightened across all modes (`5.37°–6.09°`), while pure-WSM and hybrid modes landed within `~1%` (`modeB6` via `solve_winding_field_from_wsm`: `1.2432 w` vs `1.2413 w`, `acc@0.5w 36.06%` vs `36.65%`, `wsm_angle 5.37°`, `60.3s`; `modeB3 1.4020`, `modeB4 1.3358`, `modeC1 1.2781 w`).

### Usage (Python & CLI)

```python
import numpy as np
from vesuvius_windsync import (
    WSMRayConfig,
    load_umbilicus,
    load_wsm_v3,
    run_wsm_v3_bridge_on_zarr,
    save_winding_store,
    solve_winding_field_from_wsm,
)

model, meta = load_wsm_v3("winding_surface_model_v3.pt", device="cuda")
umb = load_umbilicus("umbilicus.json")
store, wsm_nrm, wsm_coh, stats = run_wsm_v3_bridge_on_zarr(
    "vol.zarr/0",
    model,
    bbox_zyx=(3968, 6272, 512, 5248, 384, 5504),
    umbilicus_fn=umb,
    stride=160,
    cfg=WSMRayConfig(margin=16, ray_stride=24),
)
# Optional: persist rays + neural Q normals for repeated CLI solves below
save_winding_store("./wsm_v3_winding_store", store)
np.savez_compressed(
    "./wsm_v3_normals.npz",
    nrm=wsm_nrm,
    coh=wsm_coh,
    origin_zyx=stats["normals_origin_zyx"],
    span_zyx=stats["normals_span_zyx"],
)

res = solve_winding_field_from_wsm(
    store, umb, wsm_nrm, wsm_coh,
    stats["normals_origin_zyx"], stats["normals_span_zyx"],
    device="cuda",
)
res.field.save("wsm_v3_winding_field.npz")
```

```bash
# CLI: solve with precomputed WSM v3 rays + neural Q normals
windsync solve \
  --winding-dir ./wsm_v3_winding_store \
  --umbilicus ./umbilicus.json \
  --wsm-normals-npz ./wsm_v3_normals.npz \
  --force-aniso-cg --beta-rank1 25.0 --lam-sina 1.0 \
  --out-dir ./outputs/wsm_v3_solve
```

---

## License

MIT License (`LICENSE`).
