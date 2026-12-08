# Empirical Findings — LLM inference optimization results tagged by portability

Every finding below is backed by measurements in [`data/`](data/) or [`archive/`](archive/), indexed in [`experiments.jsonl`](experiments.jsonl), and tagged with its **portability scope**:

- **`[General]`** — Methodology or algorithmic principle applicable across hardware.
- **`[RDNA2]`** — Architecture-specific to `gfx1030` Wave32 / CU / WGP / `sdot4` / `fdot2`.
- **`[RX 6800]`** — Hardware-specific to the `16 GiB` / `128 MiB` MALL / `<= 215 W` RX 6800 board.
- **`[Model: GDN+GQA]`** — Specific to 64-layer hybrid Gated DeltaNet + GQA 27B architectures.
- **`[Implementation]`** — Specific to the `goss` C++/HIP codebase and `.goss` format.

---

## 1. GPU Kernels & Microarchitecture

1. **`[RDNA2]` Lower register pressure / higher occupancy can hurt performance when it breaks ILP:**
   Dropping `gqa_flash_prefill` from `119` to `94` VGPRs raised theoretical occupancy (`8 -> 10` waves/SIMD) but slowed 27K prefill (`0.975×` W4A8, `0.977×` A4) because sub-tiling and liveness fences shrank `fdot2` unrolling (`128 -> 40`). Lesson: *optimize instruction-level parallelism alongside occupancy, not occupancy alone.*
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `track3_opt96_occupancy_20261127` · [`NEGATIVE_RESULTS.md`](NEGATIVE_RESULTS.md)
2. **`[RDNA2]` Split-TU compilation (`-mcumode` vs `WGP`) + CI-enforced zero register spills:**
   Compiling `W4A4` GEMM, paged KV, `N<=8` MMVQ, and INT8 indexer in `-mcumode` (CU mode, L0$/LDS confinement) while keeping `W4A8` prefill GEMM and `topk_select` in `WGP` mode gave `+7.3%..+11.0%` E2E prefill and `+5.3%..+6.0%` `N=8` verify. Conversely, forcing `-mcumode` on `W4A8` prefill regressed `-17.3%..-22.4%` from CU wave starvation, and `-mcumode` slowed `topk_select` `+4.2%..+23.5%`. Automated HSACO checks enforce `185/185 SCR=0, VSpill=0, SSpill=0`.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `pr1_lazy_evict_mcumode_20261206`, `d4_mall_cliffs_mcumode_20261206` · [`PREFILL_DEEPDIVE_20261207.md`](archive/PREFILL_DEEPDIVE_20261207.md) · [`DECODE_DEEPDIVE_20261206.md`](archive/DECODE_DEEPDIVE_20261206.md)
3. **`[RDNA2]` XOR-swizzled LDS + unroll-4 (`cu_u4sp`) reaches `65.4%` of raw `v_dot8` ceiling:**
   Raw `v_dot8_i32_i4` peak on RX 6800 measured `64.31 TMAC/s` (`360.3 GMAC/J`). Combining `-mcumode`, `SW=128 / SA=64` XOR-swizzled LDS, unroll-4 K-loop, and early `D_wg/D_ag` prefetch (`cu_u4sp`) reached `42.04 TMAC/s` (`196.21 GMAC/J`, `+11.48%` FFN gate, `+7.70%..+11.06%` 64L E2E prefill) without register spills.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `pr2_cu_u4sp_w4a4_gemm_20261207` · [`PREFILL_DEEPDIVE_20261207.md`](archive/PREFILL_DEEPDIVE_20261207.md)
4. **`[RX 6800]` Memory-channel camping solved by staggered split-K:**
   On `W8_ROW K=6144`, `splitk2_stagger4` (`20` VGPR, `SCR=0`, `max|d|=0.0`) recovered effective bandwidth from `277.1 -> 472.35 GB/s` at `N=1` (`1.70×`) and `335.6 -> 441.97 GB/s` at `N=8` (`1.32×`), gated to `(K % 2048) == 0`. Lesson: *investigate channel-banking/stride distribution before accepting apparent bandwidth caps.*
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `track6_staggered_splitk_20261128`
5. **`[RX 6800]` `128 MiB` Infinity Cache (MALL) has sharp residency cliffs:**
   - `MALL-DMTP` (`82.27 MiB < 96 MiB` burst cap) ran cold step-1 at `0.777 ms` (`~111.0 GB/s`) and warm steps `2..7` inside MALL at `0.203–0.231 ms/step` (`373.5–425.0 GB/s`, `3.6×` speedup).
   - Disjoint active KV (`N=8`) bent `2.9×` across `68 -> 272 MiB` (`0.442 -> 1.288 ms/L`).
   - GDN recurrent state hit a `2.64×` MALL cliff between `40` layers (`120 MiB`, `0.506 ms` warm) and `48` layers (`144 MiB`, `1.336 ms` warm).
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `d4_mall_cliffs_mcumode_20261206` · [`DECODE_DEEPDIVE_20261206.md`](archive/DECODE_DEEPDIVE_20261206.md)
6. **`[RX 6800]` Conservative undervolting (`197 W / -75 mV`) outperforms warm `215 W / 0 mV`:**
   On our reference card, `197 W / -75 mV` beat warm `215 W / 0 mV` on prefill (`64K` `PV3` `853.3` vs `822.7 tok/s`, `+3.72%`), `N=8` verify (`135.5` vs `134.4 tok/s`), HumanEval wall-clock (`983.5 s` vs `1,137.8 s`, `-13.6%`), and power efficiency (`+11.5%..+13.2% tok/W`) at `-18..-19 W` and `-3..-4 °C` junction. **Critical caveat:** `-85 mV` passed parity, while **`-95 mV` produced silent logit hash flips with zero GPU crashes or `dmesg` errors**.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `pr3_tdp_undervolt_cliff_20261207` · [`PREFILL_DEEPDIVE_20261207.md`](archive/PREFILL_DEEPDIVE_20261207.md) · [`MEASUREMENT_PITFALLS.md`](MEASUREMENT_PITFALLS.md)

---

## 2. Quantization & Numerical Quality

7. **`[General]` (GPTQ + Hadamard method) / `[Model + Implementation]` (44.2% KLD magnitude) `v0.5` GPTQ + `W4_H1024` head splice:**
   Splicing the GPTQ-calibrated `v0.5` trunk with a `W4_H1024` rotated `lm_head` (`daisyrose-27b-w4h1024-p1g.goss`) cut `a4-dflash` 2K 3-domain KLD from `0.147790 -> 0.082524` (`-44.2%`) and 64K matched-tail KLD from `0.040953 -> 0.026774` (`-34.6%`), while saving `325.92 MiB` VRAM vs `W8_ROW` (which only differed by `0.0030` nats: `0.079500`) and reaching `69.60%` HellaSwag (`N=500`) with comparable HTTP throughput (`90.53 / 89.88 / 75.85 tok/s`). Separately, on the earlier RTN 4-bit pack, `a4-dflash` scored `161/164` (`98.17%`, `137.53 tok/s`) on HumanEval; HumanEval has not yet been rerun on the GPTQ pack.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `followup_pack_v05_w4h1024_20261208` (GPTQ KLD/HellaSwag/HTTP) & `cert_win4_humaneval_ifbench_gpqa_20261207` (RTN HumanEval) · [`followup_pack_ab/goss_eval/a4_dflash_v05_w4h1024.json`](data/certification_20261207/followup_pack_ab/goss_eval/a4_dflash_v05_w4h1024.json) · [`win4/a4_humaneval/summary.json`](data/certification_20261207/win4/a4_humaneval/summary.json)
8. **`[RDNA2]` `NL4-I8-G256` (`nosq_gptq` 64/64) achieves lowest KLD at identical trunk weight bytes:**
   Using a 16-entry INT8 Lloyd-Max Gaussian codebook decoded via `v_perm_b32` + `sdot4`, `nl4-precision` reached `0.053857` 2K KLD (`0.017531` 64K KLD, `71.20%` HellaSwag `N=500`, `10/10` needles) — `-34.7%` lower 2K KLD than `a4-dflash` GPTQ and lower than `oracle` (`0.076490`) at identical trunk representation size (`+0 MiB` vs `SymW4G256`). Note: total runtime VRAM for `nl4-precision` differs from `a4-dflash` because `nl4-precision` pairs the trunk with a `W8_ROW` head, `W8 kvo` sidecars, and `Native MTP` rather than `W4_H1024` + `DFlash2`.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `nl4_full64l_nosq_20261129`, `cert_win1_kld_speed_20261207`, `cert_win2_hellaswag_paired_20261207` · [`nl4_rebuild_stage3b_results.json`](data/certification_20261207/nl4_rebuild_stage3b_results.json) · [`win1/nl4_precision.json`](data/certification_20261207/win1/nl4_precision.json)
9. **`[Model: GDN+GQA]` Recurrent GDN layers require `seq_len >= 2048` calibration and FP32 state:**
   - Calibrating GPTQ Hessians on `seq_len=512` sequences corrupted `ssm_beta_alpha` and `ssm_out` Hessians across `90%` of splice regressions while leaving GQA layers unaffected; `seq_len >= 2048` fixed it.
   - Casting the `149.62 MiB` GDN recurrent state to `FP16` collapsed KLD to `3.3127`; keep GDN state in `FP32`.
   - Fixed `sq_alpha=0.5` SmoothQuant caused all `30` `L04–L18` `ffn_up/down` RTN fallbacks in `v0.5`, beaten on `6/6` probe layers by `nosq_gptq`.
   - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `step1_attribution_20261126`, `nl4_full64l_nosq_20261129` · [`step1_attribution.json`](data/historical_v1/step1_attribution.json) · [`nl4_rebuild_stage3b_results.json`](data/certification_20261207/nl4_rebuild_stage3b_results.json)
10. **`[RDNA2]` `PV3` per-tile power-of-2 FP16 `P@V` rescaling vs FP32 `PV1`:**
    On `gfx1030`, `v_dot2c_f32_f16` accumulates in FP32, so naive FP16 `P` & `V` truncation failed on extreme sinks (`PV2` `rel_l2 = 1.443e-1`). Per-tile power-of-2 `P` rescaling (`PV3` `f16pv_pscale`) beat `PV2` `504×` (`2.859e-4`) and delivered `+11.93%` `64K` prefill on `W4A4` (`859.6 tok/s` on the GPTQ pack, `64K KLD 0.0268`, `10/10` needles). Keep exact FP32 `P@V` (`PV1`) for `W4A8`.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `pr4_pv3_f16pv_pscale_20261207` · [`PREFILL_DEEPDIVE_20261207.md`](archive/PREFILL_DEEPDIVE_20261207.md)

---

## 3. Long-Context Memory, Speculation & Systems

11. **`[Implementation]` `LazyEvict` + `gpu_prefill_topk` eliminates `2.2 GiB` D2H:**
    Deferring completed-page D2H writes until eviction (`LazyEvict`) and computing prefill sparse Top-K on GPU cut `64K` D2H transfers from `2,208 -> 0 MiB` (`73,792 -> 0` syncs) and oversubscribed `80K` D2H by `-58.9%` at `0.0` parity delta.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `pr1_lazy_evict_mcumode_20261206` · [`PREFILL_DEEPDIVE_20261207.md`](archive/PREFILL_DEEPDIVE_20261207.md)
12. **`[RX 6800]` Active KV window (`active=8K` vs `16K`) and MLA (`vnext` / `mallard`) regimes:**
    - Up to `~96K`, `a4-dflash` with `active=8192` (`17 MiB/L`) cuts misses `2.51×`, speeds up `N=8` decode `+17%..+23%` (`172.7 tok/s` @ `64K`), and keeps `64K KLD <= 0.050` with `10/10` needles.
    - At `128K`, distilled `.g2ml` MLA + INT8 block indexer (`vnext`) is retrieval-validated (`5/5` 128K needles, `594.1 tok/s` prefill, `1,688 MiB` free VRAM, `0 GiB` H2D). At `262K`, `vnext` passed operational VRAM allocation and multi-turn HTTP operation (`358 MiB` free VRAM, `0 GiB` H2D, `55.39 tok/s` cached reuse); retrieval and KLD quality have not yet been measured at `262K`.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `vnext_128k_262k_mla_cert_20261207`, `cert_win1_kld_speed_20261207` · [`BRANCH4_SPECULATION_AND_VNEXT.md`](archive/BRANCH4_SPECULATION_AND_VNEXT.md) · [`win1/a4_dflash_a8k.json`](data/certification_20261207/win1/a4_dflash_a8k.json)
13. **`[General]` Adaptive speculative width (`N=4<->8`) + workload dependence:**
    Draft verify latency jumps `+13.7%..+20.1%` across `N=4 -> N=5` (`TILE_N=4 -> 8` cliff). When acceptance `tau <= 2.8` (prose, long context) or using narrow non-selector `MALL-DMTP`, `N=4` (`--max-draft 3`) beats `N=8` (`+10.8%` on `vnext`, `+26.8%` / `+35.9% tok/W` on `a4-dflash d72k`). Live HTTP decode spans `75.85 tok/s` (`d32k`) -> `90.53 tok/s` (`code`) on `a4-dflash` GPTQ (and `137.53 tok/s` on `a4-dflash` RTN HumanEval, `tau=5.65`).
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `d1_tranches_adaptive_20261206`, `followup_pack_v05_w4h1024_20261208`, `cert_win4_humaneval_ifbench_gpqa_20261207` · [`DECODE_DEEPDIVE_20261206.md`](archive/DECODE_DEEPDIVE_20261206.md)
14. **`[General]` `GossSampler` CPU fast-path cuts `top-p` sampling `26.9×` bit-exactly on `[8, 135400]` real logits:**
    On `V=135,400`, GPU logits D2H took only `0.034–0.168 ms`, while single-threaded `O(V)` sorting on CPU took up to `9.55 ms`. Replacing full sort with a streaming `top_k` min-heap (`Q-5`: `2.060 -> 0.305 ms`, `6.76×`) and a sound 4-band tail pre-filter `max_logit + T*log((1-top_p)/V)` (`pure top-p`: `9.545 -> 0.355 ms`, `26.92×` on `[8, 135400]` real logits) matched full sort with `0` ID/prob diffs.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `d5_4_goss_sampler_fastpath_20261207` · [`BRANCH5_FRONTEND_SERVER_AND_API.md`](archive/BRANCH5_FRONTEND_SERVER_AND_API.md)
15. **`[RX 6800]` Async PCIe Gen4 SDMA shadow hides `<= 896 MiB/step`:**
    Double-buffered SDMA streaming behind `[3xGDN -> 1xGQA]` hides `320–480 MiB/step` (`N=1`), `640 MiB/step` (`N=4`), and `>= 896 MiB/step` (`N=8`, `+0.30%` overhead), allowing `W8_ROW` `attn_k/v/o` sidecars (`640.4 MiB/step`) to stream from host RAM with minimal penalty.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `d6_1_paging_swar_sdma_20261206` · [`DECODE_DEEPDIVE_20261206.md`](archive/DECODE_DEEPDIVE_20261206.md)
16. **`[Implementation]` A third-party client reproduces our decode/prefill rates on the published bundle, and the speculative gain shrinks with depth but holds:**
    Measured with `llamaperf-bench 1.1.0` (its `standard-1` workload: `570`-token prompt, `256` generated, 1 warmup + 5 runs, one request at a time) rather than our own harness: `72.2 tok/s` with `DFlash2`+`SAM` against `30.7 tok/s` on the same trunk digest without speculation (`2.35–2.49×` across two sessions), with prompt speed agreeing to `1%` (`698` vs `705 tok/s`) as a check that both arms ran the same weights. At populated depth the gain is `2.40×` (`4K`), `2.18×` (`16K`), `2.18×` (`32K`), `2.14×` (`64K`) while prefill decays `1,113 -> 838 tok/s`; the `64K` prompt was read to `99.9%` of target, so no depth was silently cut. Token accounting was verified independently of the client: the server's decoder-side counter, the reported `usage.completion_tokens` and the client's observed rate agree within `0.6%` in both arms.
    - *Evidence:* [`experiments.jsonl`](experiments.jsonl) `llamaperf_bench_paired_20261208` · [`data/llamaperf_20261208/`](data/llamaperf_20261208/README.md)

**Provenance note (`2026-12-08`):** the pack most in-workspace experiments loaded, `daisyrose-27b-v0-w4head-h1024.goss`, is **not** the published trunk (`21a14dbd…`): same size, but `720` of `842` `16 MiB` chunks differ, and a `-p1g`-named symlink points at it. Results measured before the `v0.5` splice belong to the RTN donor, not to the released bundle. See [`AUDIT_ARTIFACT_PROVENANCE_20261208.md`](AUDIT_ARTIFACT_PROVENANCE_20261208.md).
