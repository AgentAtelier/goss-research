# Negative Results — rejected kernels, quantization schemes and benchmarks

In Goss, failed hypotheses are first-class research outputs. Every rejected approach below records **why it failed** (so you know whether it transfers to your hardware) and **what would justify revisiting it**.

### Rejection Categories
- **Hardware-Constrained (`HW`):** Physically blocked by `gfx1030` ISA, `445 GB/s` GDDR6, `128 MiB` MALL, `28 GB/s` PCIe, or `16 GiB` VRAM.
- **Economically Insignificant (`ECON`):** Technically works, but Amdahl ceiling sits inside the `~3%` noise floor or below effort/complexity cost.
- **Numerical Degradation (`NUM`):** Fails quality, precision-monotonicity, or stability gates.
- **Implementation-Bound (`IMPL`):** Rejected under the current kernel/engine structure; **prime candidate to revisit on other GPUs or architectures**.

---

## 1. Kernels & Hardware Execution

| # | Rejected Approach | Cat. | Evidence | Revisit Only If |
|---|---|---|---|---|
| 1.1 | **`D4-3` `flash6_xn` (`TN=4` cooperative Q-tile)** | `IMPL` / `HW` | Raised VGPRs `57 -> 103` (halving CU occupancy), cut grid parallelism `4×` at `N=4`, regressed `-0.85%..-6.52%` at `N=4` and `-1.45%..-3.64%` at sparse `36K N=8`. Reverted cleanly. | Kernel avoids `>64` VGPR cliff and beats stock `flash6` on `N=4` + sparse `36K N=8` |
| 1.2 | **`D4-4` `flash6` `split_k < 32` or adaptive `split_k`** | `HW` / `IMPL` | `sk8` lost `-2.14%..-8.61%` and `adapt_32_8_1d` lost `-21.26%..-32.66%` at `N=8`; `reduce_dyn` costs only `0.022–0.033 ms/L` and fixed `split_k=32` keeps `0.0` ULP `N=1<->8` invariance. | CU count (`!= 60`) or attention geometry changes |
| 1.3 | **`D4-5` `buffer_load` rewrite of `global_load`** | `ECON` / `HW` | Static ISA audit (`187` WGP / `183` CU kernels, `SCR=0`) showed `global_load` already has independent `vmcnt` tracking on `gfx1030`. | Specific kernel proves measurable SGPR/address savings |
| 1.4 | **`Track 3 opt96` (`>8` waves/SIMD occupancy trade)** | `HW` | Cutting `119 -> 94` VGPRs (`8 -> 10` waves/SIMD) slowed 27K prefill (`0.975×` W4A8, `0.977×` A4) by breaking `fdot2` unrolling (`128 -> 40`). | Fundamentally different inner loop or non-RDNA2 ISA |
| 1.5 | **`Track 4b` AQL micro-fusion (`F1..F6`)** | `ECON` | Combined theoretical ceiling capped at `0.69–0.88 ms/step` (`1.5–1.9%`), inside `3%` noise floor. | Launch latency (`~33 us`) or step shape grows materially |
| 1.6 | **`PR1-3` `-mcumode` on `W4A8` prefill GEMM** | `HW` | Regressed `-22.36%` (`4K`) and `-17.34%` (`16K`) from CU wave starvation; split-TU (`WGP` for `W4A8` + `topk`, `-mcumode` for `W4A4` + paged KV + indexer) wins cleanly. | Different GEMM tile schedule eliminates CU starvation |
| 1.7 | **`PR2` `cu_swiz` u2 & `swiz_regdb` double-buffer** | `HW` | `cu_swiz` u2 slipped `-0.46%..-0.50%`; `swiz_regdb` hit `145` VGPRs (`SCR=20, VSpill=4`, `-27.01%`). `cu_u4sp` hit `42.04 TMAC/s` (`SCR=0`). | Accumulator VGPRs drop below `64` |
| 1.8 | **`PR4` `PV2` (naive FP16 `P@V`) & `PV4`/`PV5`** | `NUM` | `PV2` suffered `rel_l2 = 1.443e-1` (`504×` worse than `PV3`) on extreme sinks; `PV4`/`PV5` degraded 64K KLD (`0.0309`/`0.0275` vs `PV3` `0.0257`). | Exact FP16 rescaling proof (already solved by `PV3` for `W4A4`) |
| 1.9 | **`PR5` FP8 indexer & `-mcumode` `topk_select`** | `HW` | FP8 `indexer_score` ran `5.71×–10.59×` slower than INT8 on `gfx1030`; `-mcumode` slowed `topk_select` `+4.2%..+23.5%`. | **Revisit on RDNA4 / CDNA3 / Ada+ with native FP8 dot/tensor instructions** |
| 1.10 | **`Dequant -> FP16` prefill GEMM** | `HW` | `3.26–6.26 TFLOPS` vs native `sdot4` `20.20` / `rocBLAS INT8` `30.16 TFLOPS`. | On GPUs with fast FP16 tensor cores and fast `INT4->FP16` dequant |
| 1.11 | **ISA `slc`/`glc` MALL pinning, passive retention, `hipDeviceMallocUncached`** | `HW` | Warm `GDN30` regressed `149.5 -> 198.5 us` (`-14%` streaming); `256 MiB` streaming erased passive retention; `Uncached` showed no read win. | Verified hardware-level selective LLC pinning |
| 1.12 | **`hipGraphLaunch`, `60`-WG persistent, `Dual-ACE <25 us`** | `HW` / `IMPL` | `hipGraphLaunch` `-1.1%..-3.2%`; `60`-WG persistent `+31.6%` slower (`4` waves/CU starvation); Dual-ACE `-20%..-48%` from `hipEvent` overhead `<25 us`. | Runtime/driver lowers graph/event overhead or kernels exceed `25 us` |
| 1.13 | **`GEMM \|\| Attn`, `GEMM \|\| GDN`, `ub > 512` / vertical `N`-tiling** | `ECON` | `GEMM \|\| Attn` `-0.81%`; `GEMM \|\| GDN` `-2.71%` at `10%` GDN share; vertical `N`-tiling `+0.48%` (noise). | Model architecture has larger non-GEMM share (`>20%`) |
| 1.14 | **`D6-1` multi-thread/coherent paging & `D6-4` SWAR 12-bit BF16** | `HW` | `2T/4T` `memcpy` regressed `-2.1%..-37.5%`; `hipHostMallocCoherent` slowed H2D `26.55 -> 23.01 GB/s`; SWAR 12-bit BF16 lost `5.81×–7.24×` to `W8_ROW` `sdot4`. | Different CPU memory topology or hardware BF16 ISA |
| 1.15 | **`PR3` `pp_power_profile_mode = 5 COMPUTE`** | `ECON` | Neutral in warm steady-state (`-0.13%..+0.06%`) while forcing manual DPM lock. | Driver DPM firmware changes |

---

## 2. Quantization & KV Cache

| # | Rejected Approach | Cat. | Evidence | Revisit Only If |
|---|---|---|---|---|
| 2.1 | **`< 4.0 bpw` weight floor (`W3` / `W4-W3`)** | `NUM` | Lost `3.61 dB+` SQNR on 27B, failing quality bar. | New sub-4-bit codebook beats `W4_G256` SQNR & KLD on 64L |
| 2.2 | **`asym_w4_g256` on silicon** | `HW` | Beat `sym_w4_g128` by `+0.14 dB` offline, but `63`-VGPR schedule broke `sdot8` ILP on RX 6800 (`+23.7%..+26.8%` regression on `N=8` verify). | **Revisit on GPUs without `sdot8` register-ILP cliff** |
| 2.3 | **Uniform `Q4/Q4` KV & `q8_v4asym` KV** | `NUM` / `HW` | `H_256` `Q4` K degraded `>2×` at `32K`; `q8_v4asym` regressed 64L KLD (`+0.00248`), whereas `Q8/Q8` is higher quality and `7.1–9.3%` faster than `Q8/Q4` (`V_q4` unpack tax). | Only with shielded sinks/recent pages (`D3b-B` recency-tiered pool) + needle gate |
| 2.4 | **`D3b-A` dynamic active-set `Q8/Q4` for speed** | `HW` | Saves `0 MiB` VRAM (`2,176 MiB`), reads `20.0 MiB/L` (more than uniform `Q8/Q8 @ active=8K`'s `17.0 MiB/L`), and pays `Q4` unpack tax. | Never for decode bandwidth over `Q8/Q8 @ active=8K` |
| 2.5 | **`D5-3` / `D6-2` `ExactFunnel` 3-pass `W4 -> W8` `lm_head`** | `HW` / `ECON` | On `128` real post-L63 hidden states (`V=135.4K`), `N=8` candidate union was `13.3–14.4%` (`3.29–5.23 ms` PCIe) on greedy and `100.00%` on `Q-5` & `top-p=0.95`. | Host-to-GPU BW grows `>4×` or greedy-only narrow use case |
| 2.6 | **`W8` outlier side-slab (`#2`), bit-frozen scale opt (`#6`), fixed `sq_alpha=0.5`** | `ECON` / `NUM` | Side-slab `+0.08 dB` / `232 MiB`; bit-frozen `+0.05 dB`; fixed `sq_alpha=0.5` caused all `30` `L04–L18` RTN fallbacks (`nosq_gptq` won `6/6` probes). | Learned per-layer alpha with full-64L calibration |
| 2.7 | **In-place `NL4 -> INT4` prefill FFN & dynamic `A4`/`A8` routing** | `NUM` | In-place `NL4 -> INT4` collapsed (`+0.231` nats); dynamic `A4`/`A8` routing reached `38.7%` (< `50%` oracle gate). | Native `NL4`-calibrated `A4` prefill path |
| 2.8 | **Removing `K=17408` FP16 spill, per-256 `A8`, `FP16` GDN state** | `NUM` | Removing spill regressed `+0.002123` KLD; per-256 `A8` regressed `+0.001924`; `FP16` GDN state collapsed (`3.3127` KLD). | Trained low-precision GDN state parameterization |

---

## 3. Speculation, Sampling & Long-Context Systems

| # | Rejected Approach | Cat. | Evidence | Revisit Only If |
|---|---|---|---|---|
| 3.1 | **`Track 5` TreeWY `N=16` & Gear 3 (`N=12, 16`)** | `IMPL` / `ECON` | Sharp target entropy caps `N=16/N=8` oracle at `1.04–1.15×`; without a `TILE_N=16` kernel, `N>8` falls back to prefill (`43.1 -> 76.1 ms` @ `4K`). | Dedicated small-N `TILE_N=16` kernel + higher-entropy target |
| 3.2 | **`D1b` 7-step Viterbi & `D1c` sequential `B=2 x N=4` Tree2** | `NUM` / `IMPL` | Viterbi hurt `tau` on `8/8` runs (`-0.08..-0.43`); sequential `Tree2` added `+1.7..+7.5 ms` re-reading GQA linears (`-0.4%..-1.0%` @ `16K/61K`). | Single-pass masked verify kernel eliminates sequential GQA re-reads |
| 3.3 | **Self-drafting (`#5a/#5b`) & SwiGLU dead-tile skipping (`#4`)** | `HW` / `ECON` | 3-bit self-drafter reads `8.68 GiB/tok` (`~20 ms/tok` vs `DFlash2` `5.0 ms`); SwiGLU dead tiles touch only `2.32%` of decode bytes (`~0.58 ms` ceiling). | Hardware memory bandwidth `>1.5 TB/s` |
| 3.4 | **`D5-4` GPU SRAM `FMMS` & `EntroLUT` serial entropy coding** | `ECON` / `HW` | Logits D2H is `0.034–0.168 ms` (`0.10–0.39%`); CPU `GossSampler` fast-path cuts `Q-5` `6.76×` and `pure top-p` `26.92×` bit-exactly. Serial entropy coding is anti-SIMT. | Never for CPU-side sampling |
| 3.5 | **`D6-5` host-backed key index `<= 262K` & `MALL-DMTP` on paged KV** | `ECON` / `NUM` | Mean-Key / compressed QSA index takes `<= 128 MiB` through `262K` (fits in VRAM); `mall_dmtp` adds `0.000` `tau` beyond `mtp_k1` on paged `a4`. | Context `>= 512K–1M` where index exceeds VRAM |
| 3.6 | **`PR6` cold `32K+32K` splice & lexical repetition CoT gating** | `NUM` | Cold `32K+32K` spiked `first64` KLD (`0.157–0.180`) and failed `ALPHA` (`9/10`); lexical repetition AUROC on runaway CoT was `0.544–0.678` (use external verifiers). | Segment-independent training |
