# Goss Prefill Compute & TDP Deep-Dive (6-Point Program)

**Created:** 2026-12-06 · **Updated:** 2026-12-07 · **Card:** RX 6800 (`gfx1030`, `60` CUs / `30` WGPs, `16,185 MiB` VRAM, `128 MiB` MALL, `<= 215 W` TDP hard cap)
**Parent Roadmap:** `STACK_EXPLORATION.md` (`Layer 0B`) · **Sibling:** [DECODE_DEEPDIVE.md](DECODE_DEEPDIVE_20261206.md) (`Layer 0A`, `D1`–`D6` `done`)
**Key Prior Receipts:** `prefill_het_20261205/REPORT.md`, `prefill_attn_overlap_20261205/REPORT.md`, `m0/REPORT.md`, `bw2-20261201T150617Z/REPORT.md`, `nl4gemm-swiz-20261201T171653Z/REPORT.md`, `d3_active_kv_20261206/REPORT.md`, `d4_mall_20261206/REPORT.md`

---

## Standing Execution & Falsification Rules

   - `GEMM ‖ Attention` 2-stream overlap (`-0.81%`, `1.8%` conversion, `prefill_attn_overlap_20261205/REPORT.md`);
   - `ub > 512` or vertical `N`-tiling of `Gate+Up->SwiGLU->Down` (`+0.48%`, inside `-0.49%` drift, `prefill_het_20261205/REPORT.md`);
   - Per-token/chunk dynamic `A4`/`A8` prefill routing (`38.7% < 50%` oracle gate, non-monotone);
   - `Dequant -> FP16` prefill GEMM (`ELIMINATED 1.3`: `3.26–6.26` vs `sdot4` `20.20` / `rocBLAS INT8` `30.16 TFLOPS`);
   - Occupancy `> 8` waves/SIMD (`Track 3 opt96`: `0.975×`);
   - In-place `NL4 -> INT4` prefill FFN (`+0.231` nats collapse, `m0/REPORT.md`);
   - Naive lossy packed `P@V` (`v_dot2`/`v_dot4` without root-cause precision fix or explicit owner trade; `Q5A` / `P4`).
2. **Hardware safety cap (`<= 215 W` strictly) & standing envelope (`197 W / -75 mV` from `PR5` onward):** Never test `power1_cap > 215 W` (do **not** test up to `247 W`). Longevity of this single RX 6800 is non-negotiable. Since `2026-12-07 12:33`, `/etc/systemd/system/rx6800-power.service` holds the card at **`197 W` + `-75 mV`** (`0 BOOTUP_DEFAULT / auto`) as the standing benchmark/daily envelope (`PR1`–`PR4`, `PR6` ran at `215 W / 0 mV`). Every prefill run must log `power1_cap`, `OD_VDDGFX_OFFSET`, `sclk`, board watts, and GPU edge + junction/hotspot temperature (`0.2 s` polling via `hwmon`).
4. **Static HSACO & parity discipline:**
   - Every newly compiled kernel object must pass `audit_hsaco.py` (`SCR=0, VSpill=0, SSpill=0`, exact kernel count).
   - **Negative controls mandatory:** Every correctness harness must fail on all-zero outputs and mutated inputs/weights; force device sync before stopping timers.
   - **Same-lease ABBA & explicit `--trunk`:** Measure sub-3% and clock-sensitive `215 W` deltas via same-lease ABBA median-vs-median, passing `--trunk w4` (or `--trunk nl4`) explicitly so the `W4`/`NL4` header-identity trap never recurs.


---

## Baseline Prefill Map (2026-12-06)

- **`daisyrose-a4` (`W4_H1024`, `--prefill-a4 all`, `ub=512`, `sparse=16,384`, `215 W` cap):**
  - `1,132.7 tok/s` (`2K`) -> `839.2 tok/s` (`16K`) -> `717.0 tok/s` (`32K`) -> `664.4 tok/s` (`64K`) -> `643.3 tok/s` (`96K`) (`a4_cert_20261204`, `d3_active_kv_20261206`).
  - **4K device split (`7,077.8 ms`, `215 W`, `sclk` throttled):** `74.4%` `W4A4` GEMM · `12.2%` GQA attn/Mean-Key · `9.8%` GDN scan/conv · `3.6%` norm/SwiGLU/guard/copy (`prefill_het_20261205`).
  - **64K device split (`190,505 ms`, `215 W`, `sclk` throttled):** **`48.4%` GQA `Q8/Q8` FP32-`P@V` attn/Mean-Key** (`179–202 W` alone) · **`44.0%` `W4A4` GEMM** · `5.8%` GDN · `1.8%` other.
  - **`goss2` vs `runtime` 16K gap (`m0/REPORT.md` §4.1):** `goss2` `836.6` vs `runtime` `942.8 tok/s` (`-11.3%`) attributed to `goss2` paged attention + synchronous `flush_completed_pages` D2H per chunk.
- **Note on `NL4`:** `daisyrose-27b-nl4-i8-g256.goss` is currently absent from disk pending its scheduled GPU rebuild (`STATE.md`); `BW-2` already attributed its `-16.7%` gap to trunk GEMM (`1.371×`), and `nl4gemm-swiz` recovered `+5.28% @ 16K` / `+4.81% @ 49K` bit-exact.

---

## The 6 Prefill Deep-Dive Points (`PR1`–`PR6`)

| # | Point | First-Principles Question | Status | Receipt |
|---:|---|---|---|---|
| **1** | **PR1: Runtime Syncs, Async/Lazy D2H Flush, GPU Prefill Top-K, `-mcumode` & `G6`** | How much of the `-11.3%` `goss2`-vs-`runtime` prefill gap comes from eager `flush_completed_pages` syncs (`32×` per-page D2H + `hipStreamSynchronize` on every chunk even when `pop <= pool`), CPU `attend_prefill_sparse` Top-K, WGP vs `-mcumode`, and does eliminating them resolve `G6` (`30,720`-tok call collapse)? | `done` (`LazyEvict` + GPU Top-K `+0.6..+1.2%` & `-2.2 GiB` D2H **GO**; `-mcumode` `W4A4` `+7.3..+11.0%` **GO**, `W4A8` `-17..-22%` **CLOSE**; `G6` resolved) | `pr1_runtime_20261206/REPORT.md` |
| **2** | **PR2: `W4A4` GEMM Silicon Ceiling, `SW=132/SA=68` Swizzle & Quant Audit** | Can XOR-swizzled LDS (`SW=128, SA=64`, tested both separately and with `-mcumode`), K-loop unpack/accumulator tuning, and shared-input `H_1024 + A4` elimination push `W4A4` GEMM `MAC/J` higher under the `215 W` TDP cap? | `done` (`-mcumode + swiz_u4sp` **GO** `+11.48%` FFN `196.2 GMAC/J`, `+7.70%..+11.06%` 64L E2E; `cu_swiz` u2 & `regdb` **CLOSE**; `H_1024+A4` verified `0` redundant calls, `3.16%`) | `pr2_w4a4_gemm_20261206/REPORT.md` |
| **3** | **PR3: `<= 215 W` Hardware-Safe TDP Envelope (`COMPUTE` Profile & Undervolt)** | Within a strict **`<= 215 W`** cap (`197 W` & `215 W`, zero `>215 W` testing), how much `tok/s`, `tok/W`, `sclk`, and junction-temp headroom do `pp_power_profile_mode = 5 COMPUTE` and conservative negative `OD_VDDGFX_OFFSET` steps unlock on prefill and `N=8` verify? | `done` (`COMPUTE` **CLOSE** `+0.06%`; UV `-50 mV` rec / `-75 mV` max **GO** `+2.4..+3.9%` & `PR4 PV3` `+3.85%`; `197 W + -75 mV` **GO OPT-IN** `+11.5% tok/W`; **owner adopted via `rx6800-power.service`**) | `pr3_tdp_uv_20261207/REPORT.md` |
| **4** | **PR4: `64K` Attention Frontier & `Q5A` Root-Cause Diagnosis** | On `gfx1030`, `v_dot2c_f32_f16` accumulates in FP32, so why did `Q5A` lose `+0.0051` KLD (`P_f16 +0.00318`, `V_f16 +0.00236`) — and can per-row/tile `P` rescaling or `D3b`-style tiered FP32/FP16 tiles reclaim `48.4%` 64K attention without KLD loss, alongside `sp8k_dec16k` + Mean-Key split? | `done` (`f16pv_pscale` `PV3` **GO** for `W4A4` `+11.9%` @ `64K` `824.1 tok/s`, `64K KLD 0.0257 < 0.0266 PV0`, `10/10` needles; `sp8k_dec16k` **OPT-IN** `990.0 tok/s` `64K KLD 0.0388`; `PV2/PV4/PV5` **CLOSE**; Mean-Key `1.84%`) | `pr4_attn_64k_20261207/REPORT.md` |
| **6** | **PR6: Prefix Splice / Mid-Prompt Edit Reuse (`BW-4` GDN State Splicing)** | Under realistic **length-changing** mid-prompt edits (inserting/deleting lines inside a `16K–32K` file, not just equal-length replacement) plus `32K+32K` split and `10` cross-file needles, does Tier-0 GDN affine + Pre-RoPE KV splicing hold `KLD <= 0.05` downstream of the edit boundary? | `done` (Bifurcated: **Mid-prompt edits `TIER-0 PASS`** `KLD=0.0009..0.0020`, `10/10` needles; **Cold `32K+32K` `CLOUD-GATE`** `first64 KLD=0.157..0.180`, `9/10` needles -> `P-4`) | `pr6_splice_20261207/REPORT.md` |

---

## Point Specifications

### PR1 — Prefill Runtime Syncs, Async/Lazy D2H Flush, GPU Prefill Top-K, `-mcumode` & `G6` (`done`, 2026-12-06)
Receipt: `pr1_runtime_20261206/REPORT.md` (`--trunk w4`, `W4_H1024`, `8/8` `--unit-topk` `0` mismatches + neg ctrls PASS, resident `20K` & oversubscribed `45K @ pool=40K` + 8-tok decode `0.000000e+00` bit-exact parity, `all SCR=0`, `gtt_delta = 0`, `temp_junc_max = 94 °C`, `power1_cap = 215 W`).
1. **Eager vs Async SDMA vs `LazyEvict` + `gpu_prefill_topk` (`PR1-1` & `PR1-2`):** Eliminating `552 -> 0 MiB` (`16K`) and `2,208 -> 0 MiB` / `73,792 -> 0` syncs (`64K`) + GPU prefill sparse Top-K saves `2.2 GiB` D2H (`-58.9%` at `80K` oversubscribed) cleanly at `0.0` parity delta, yielding `+0.56%..+1.18%` wall gain (`64K`: `661.1 -> 668.9 tok/s`, `16K`: `832.3 -> 837.8`). **Refutes `m0/REPORT.md` §4.1 attribution:** `flush_completed_pages` was `<1%`, NOT the `-11.3%` `goss2`-vs-`runtime` 16K gap.
2. **`-mcumode` vs `WGP` Prefill ABBA (`PR1-3`, unblocks `D4-2`):** Same-lease ABBA (`-0.10%` drift @ 64K) proves **`W4A4 all` (`goss2_kernels.o` + `kernels_paged_kv.o`) gains `+7.32%` @ `4K` (`1,096.8 -> 1,177.2`), `+9.79%` @ `16K` (`839.6 -> 921.8 tok/s` — closing ~80% of `runtime`'s `942.8` gap!), and `+10.97%` @ `64K` (`670.3 -> 743.8 tok/s`, `+10.97% tok/W`)**. Conversely **`W4A8 off` (`kernels_linear.hip`) regresses `-22.36%` @ `4K` / `-17.34%` @ `16K`** (`sclk` jumps `2,178 -> 2,333 MHz` from CU wave starvation). Ship split TU: keep `gemm_w4_g256*` WGP, compile `goss2_kernels.o` + `kernels_paged_kv.o` + `N<=8` `mmvq` `-mcumode`.
3. **`G6` (`32K + 30,720`-tok call, `PR1-4`):** Resolved on post-`D2`/Option-B runtime: `614.3 tok/s` single-call vs `617.7` `chunk=4K` vs `624.7` resident `0`-H2D (`sparse=8K` hits `809.3 tok/s`; `ub=256->512` cuts cold H2D `3,861->1,556 MiB`).

### PR2 — `W4A4` GEMM (`SW=132, SA=68`) & Compute-Bucket Audit (`done`, 2026-12-07)
Receipt: `pr2_w4a4_gemm_20261206/REPORT.md` (`--trunk w4`, `W4_H1024`, `0.000000e+00` bit-exact CPU/GPU/64L parity + neg ctrls PASS, `all SCR=0`, `gtt_delta = 0`, `temp_junc_max = 93 °C`, `power1_cap = 215 W`).
1. **Static & K-loop / `H_1024+A4` Audit (`PR2-1` & `PR2-4`):** Raw `v_dot8_i32_i4` silicon ceiling is **`64.31 TMAC/s`** (`360.3 GMAC/J` @ `178.5 W`). `acc_f[8][4] + tmp[8][4]` = 64 VGPRs leaves zero headroom for LDS->reg double-buffering (`swiz_regdb` spills `SCR=20, VSpill=4` at `wpe=8` and drops `-27.01%` to `30.27 TMAC/s` at `145` VGPRs / `wpe=6`). Shared-input projections (`Q+K+V`, `gate+up`, `qkvz+ba`) already emit the minimum `256` `H_1024+A4` calls/chunk (`2,048` across 8 chunks @ 4K in `rocprofv3`: `115.24 ms` = `3.16%` WGP vs `120.46 ms` = `3.58%` CU).

### PR3 — `<= 215 W` Hardware-Safe TDP Envelope (`done`, 2026-12-07)
Receipt: `pr3_tdp_uv_20261207/REPORT.md` (`--trunk w4`, `W4_H1024`, `--prefill-a4 all`, `pool=66560`, `19` legs across Phases A/B/C, `9,441` telemetry samples @ `0.2 s`, `100%` `0.0` bit-exact logit-hash parity + `PR3_NEG_CTRL PASS`, `0` `dmesg` GPU errors, `gtt_delta = 0`, `temp_junc_max = 94.0 °C`, `power1_cap <= 215 W`; experiment restored stock sysfs, and owner then enabled `/etc/systemd/system/rx6800-power.service` at `12:33` for `197 W / -75 mV` standing operation).
2. **Conservative Undervolt (`OD_VDDGFX_OFFSET`, `GO` opt-in: `-50 mV` daily / `-75 mV` max verified):** All 4 ladder steps (`-25 / -50 / -65 / -75 mV`) passed `100%` bit-exact. Against warm `215 W 0 mV` (`1,089.0 / 661.25 / 134.38 tok/s`, `-0.009%` `64K` drift): **`-50 mV`** (daily `+25 mV` margin) hits `2,320 MHz` ceiling at `64K` (`+2.63%` `4K` `1,117.6`, `+2.41%` `64K` `677.15`, `+1.73%` `N=8` `136.70`), and **`-75 mV`** (2-leg confirmed) lifts `4K` `+3.89%` (`1,131.3`), `64K` `+3.11%` (`681.78`, `209.5 W`, `+5.81% tok/W`), `N=8` `+2.07%` (`137.15`, `208.0 W`, `+5.50% tok/W`). On `PR4` (`cu_u4sp + PV3`) `64K` ABBA (`+0.0009%` drift), `-75 mV` lifts **`822.68 -> 854.31 tok/s` (`+3.85%`, `+3.85% tok/W`, `+100 MHz`)**.
3. **`197 W` Cap + `-75 mV` (`GO` opt-in longevity/efficiency) & Margin Cliff (`out_margin/summary.json`):** At `0 mV`, `197 W` trails warm `215 W` by `-2.1%..-2.5%`; at `-75 mV`, **`197 W` beats warm `215 W 0 mV` on all workloads** (`1,107.2` `4K` `+1.67%`, `672.14` `64K` `+1.65%` / **`+11.50% tok/W`**, `135.53` `N=8` `+0.86%`, and `PR4 PV3 64K` `853.32` `+3.72%` / `+13.2% tok/W`) at `-18..-19 W` and `-3..-4 °C` junction (`91 vs 94 °C` `64K`, `87 vs 91 °C` `N=8`). Margin probe at `197 W` (`-85 -> -95 mV`) passed `-85 mV` (`pr3 + PR4 PV3`) and hit a **silent logit flip on `PR4 PV3` at `-95 mV`** (`a7457b7d24f8fc53 != 3966154cc70cf51a`, `0` crashes/`dmesg` errors) -> `10 mV` margin below `-75 mV` (`-65 mV` for `+20 mV` unattended margin).

### PR4 — `64K` Attention Frontier & `Q5A` Root-Cause Diagnosis (`done`, 2026-12-07)
Receipt: `pr4_attn_64k_20261207/REPORT.md` (`--trunk w4`, `W4_H1024`, PR2 `-mcumode + cu_u4sp`, `14/14 SCR=0` `<= 123` VGPRs, `0.000000e+00` self-check & `PV1` parity + neg ctrls PASS, `70/70` passkey needles PASS, `gtt_delta = 0`, `temp_junc_max = 94 °C`, `power1_cap = 215 W`).
1. **`Q5A` Root-Cause & `f16pv_pscale` (`PR4-1`):** `prose_2k` `V_Q8` has **`0.0000%` FP16 subnormals** across all 16 GQA layers (`GQA#14/15` `v_amax = 84.3/129.2`); `Q5A`'s `+0.005` 2K self-KLD comes from 10-bit FP16 mantissa truncation on both `P` & `V` triggering non-additive `A8_split`/GDN rounding flips while `PPL` stays flat/improves (`1.6214 -> 1.6009..1.6068`). On extreme-sink stress (`delta=17`), per-tile power-of-2 `P` rescaling (`PV3` `f16pv_pscale`) beats naive `PV2` **`504×`** (`rel_l2 = 2.859e-4` vs `1.443e-1`). At `64K` `corpus_ext_131k` (`W4A4` vs `dense_exact`), `PV3` beats `PV0` (`KLD = 0.0257` vs `0.0266`, `Top1 = 494` vs `487/512`), passes `10/10` needles, and delivers **`+8.36%` @ `16K`** (`919.3 -> 996.2 tok/s`) & **`+11.93%` @ `64K`** (`736.3 -> 824.1 tok/s`, `+11.67% tok/W`); `96K` hits `806.0 tok/s` (`+12.5%`). **GO for `--prefill-a4 all`**; keep `W4A8` exact parity on FP32 `P@V`. `PV2` and tiered `PV4/PV5` (`64K KLD = 0.0309/0.0275`) are **CLOSE**.
2. **`fp32pv_opt`, Mean-Key Split & `64K` `rocprofv3` (`PR4-2` & `PR4-4`):** Lossless `PV1` (`0`-way `V` swizzle, `0.000000` KLD) gains `+3.73%` 16K attention micro (`19.96 -> 19.24 ms`) and `+0.91%` 64K E2E (`736.3 -> 743.0`). `L=65,536` `rocprofv3` verifies `1.0×` K/V traversal (`2,048` flash calls, `0` cold H2D) and decouples `goss2_score_chunk_meankey_max` (**`1,588.7 ms` = `1.84%`**) from `gqa_flash_prefill` (**`38,643.2 ms` = `44.65%`** -> **`28,685.0 ms` (`-25.77%`)** under `PV3`, cutting total device time `86,551 -> 76,899 ms`).

### PR6 — Prefix Splice / Mid-Prompt Edit Reuse (`BW-4`) (`done`, 2026-12-07)
Receipt: `pr6_splice_20261207/REPORT.md` (`--trunk w4`, `W4_H1024`, `W4A8` exact dense, `37/37 SCR=0`, `Unit 1/2/3` + `fork` self-check + neg ctrls PASS, `gtt_delta = 0`, `temp_junc_max = 94.0 °C`, `power1_cap = 215 W`).
1. **Mid-Prompt Code Edit Reuse (`W1` + `3A_edit`, `TIER-0 PASS`):** Across length-changing insert (`+143`), delete (`-169`), equal-length (`0`), and short-suffix (`C=2,048`, `+143`) edits on `say.py + test_one_make.py`, Tier-0 GDN affine (`M_C`, `6.4 ms`) + Pre-RoPE KV shift achieves **`KLD = 0.000859–0.001963`** (`n=1` `0.000492`, `10/10` cross-file needles, `0` stale `B_old` hits); dropping RoPE shift degrades `2.84×–4.67×`, and on `1D_short` (`695/2,304` heads `||M||_F >= 0.1`) `M_C` cuts KLD **`-28.9%`** (`0.002066 -> 0.001469`).
