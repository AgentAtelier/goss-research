# Porting Guide — applying these findings to another GPU or model

This guide is for an engineer or AI agent starting an inference optimization project on a **different GPU** (NVIDIA Ada/Blackwell/Ampere, AMD RDNA3/RDNA4/CDNA, Apple Silicon, Intel Arc) or a **different model architecture**.

---

## 1. What to Measure First on Your Target Hardware

Before optimizing kernels or quantization formats, fill out [`HARDWARE_PROFILE_TEMPLATE.md`](HARDWARE_PROFILE_TEMPLATE.md) using simple microbenchmarks:

1. **Sustained HBM/GDDR read+write bandwidth** (not datasheet peak—e.g., RX 6800 datasheet is `512 GB/s`, sustained decode ceiling is `~445 GB/s`).
2. **Effective LLC / L2 cache capacity & eviction cliff** (sweep working set sizes `16 MiB -> 512 MiB` to find where latency jumps—on RX 6800's 128 MiB MALL, `64–96 MiB` bursts stay hot while `>128 MiB` collapses `2.38×–2.64×`).
3. **Native low-precision compute throughput & accumulator behavior** (e.g., `INT4`/`INT8` dot products, `FP16`/`BF16` tensor cores, `FP8` support, FP16 accumulation vs FP32 accumulation precision).
4. **Host-to-Device (PCIe / Unified Memory) sustained bandwidth** under single-stream and concurrent-kernel load.
5. **Thermal / power-cap clock stability** (log clocks, watts, and junction temperature at `0.2 s` intervals during a sustained 60-second GEMM/attention load).

---

## 2. Which Goss / RX 6800 Assumptions You Must Discard

Do **not** blindly copy RX 6800 (`gfx1030`) implementation choices onto another architecture:

| Goss / RX 6800 Choice | Why It Was Made on `gfx1030` | What to Do on Other Hardware |
|---|---|---|
| **RDNA2 `sdot4` / `v_dot8_i32_i4` & `-mcumode` vs `WGP` split** | `gfx1030` has no matrix/WMMA cores, Wave32 CU vs WGP L0$/LDS boundaries, and `64` VGPR occupancy cliffs | Re-measure native tensor/matrix instructions (WMMA on RDNA3/4, Tensor Cores on NVIDIA, MFMA on CDNA); occupancy/register cliffs differ completely |
| **`NL4-I8-G256` (`v_perm_b32` + `sdot4`) codebook** | Tailored to RDNA2 VALU `v_perm_b32` + `sdot4` when `asym_w4` broke `sdot8` ILP | On GPUs with native `W4A16` / `FP8` / `INT4` tensor cores, asymmetric or `g128`/`FP8` formats may have zero unpack penalty |
| **Strict `16,185 MiB` VRAM + `128 MiB` MALL 4-tier ledger** | Driven by 16 GiB card capacity vs `~13.1 GiB` 27B weights | Recalculate your VRAM headroom; on `24–80 GiB` cards or unified-memory APUs/Macs, host KV paging and `lm_head` 4-bit compression (`W4_H1024`) may be unnecessary |
| **`Q8/Q8` paged KV + `W8_ROW` sidecar streaming** | PCIe Gen4 async SDMA hid `<=896 MiB/step` behind `3xGDN -> 1xGQA` on 27B | On unified memory (Apple/Strix Halo) or NVLink/large-VRAM cards, keep `W8` tensors resident and test `FP8`/`Q4` KV directly against native ISA |
| **P1G-EU pruned vocab (`135,400`)** | Saved `~1.1 GiB` host RAM and shrunk `lm_head` (`325.9 MiB` @ `W4` vs `W8`) | Keep full vocabulary unless VRAM/RAM budget is similarly tight |

---

## 3. What Transfers Directly (Even Across Vendors)

1. **The experimental & verification harness pattern:**
   - Static binary/object register-spill audits (enforcing spill-free builds in CI).
   - Pure-CPU container probing, resource ledger validation (`--dry-run`), and bit-exact sampler tests (`GossSampler`).
   - Negative controls (`--neg-ctrl`: zero-logit check + 1-token mutation check) and batched-vs-sequential parity checks (`--self-check`).
   - Same-session ABBA sweeps with `0.2 s` power/clock/temperature logging.
2. **Quantization & evaluation methodology:**
   - Zero-overlap 16-gram audits between calibration and evaluation corpora.
   - Precision-monotonicity gating before trusting any new KLD/PPL benchmark.
   - Matched-tail long-context scoring (`--match-tail`) instead of cross-window dense PPL.
   - `seq_len >= 2048` calibration rule for recurrent / linear-attention (`GDN`) layers.
3. **Architecture-level insights for hybrid GDN+GQA models:**
   - GDN recurrent state (`149.6 MiB` FP32) collapses if naively cast to FP16 (`3.31` KLD) — keep recurrent state in FP32.
   - `GossSampler` CPU fast-path (streaming `top_k` min-heap + exact tail pre-filter for pure `top_p`) eliminates multi-millisecond CPU sampling bottlenecks on large vocabularies (`V >= 135K`) on any host CPU.

### Tools Usable Without Compiling Goss or Owning an AMD GPU

Several Python tools in this repository and in [`AgentAtelier/goss-rdna2`](https://github.com/AgentAtelier/goss-rdna2) run standalone on any CPU host:
- `tools/audit_research_repo.py` and `tools/build_clean_needles.py` (`goss-research`): audit corpora/links and construct sanitized needle probes for any tokenizer.
- `eval/scripts/eval_stats.py` (`goss`): Wilson 95% CI, exact two-sided McNemar, paired bootstrap CI, and strict JSON key checks.
- `eval/scripts/run_humaneval.py`, `run_ifbench.py`, `run_gpqa_diamond.py`, and `run_http_throughput.py` (`goss`): OpenAI-compatible HTTP evaluation runners usable against any `/v1/chat/completions` server (note: run HumanEval inside an isolated container/VM with `--allow-unsafe-code-exec`).
- `tools/audit_datasets.py` (`goss`): 16-gram train/eval overlap check (`--research-root /path/to/goss-research`).

---

## 4. Historical Negative Results Worth Re-Testing Elsewhere

Do **not** treat hardware-specific or implementation-specific rejections in [`NEGATIVE_RESULTS.md`](NEGATIVE_RESULTS.md) as universal laws. Specifically revisit these on new GPUs:

- **FP8 attention / indexer (`PR5`):** Rejected on `gfx1030` (`5.7–10.6×` slower due to lack of FP8 instructions); likely a **strong win** on RDNA4, CDNA3, or Hopper/Ada/Blackwell.
- **Asymmetric `W4_G128` / `Q4` KV (`asym_w4`, `D3b`):** Rejected on `gfx1030` due to `63`-VGPR `sdot8` ILP and `Q4` unpack tax; worth re-evaluating on GPUs with hardware `INT4`/`FP4` dequant or higher VALU-to-bandwidth ratios.
- **FP16 `P@V` (`PV2`):** Failed without rescaling; per-tile power-of-2 rescaling (`PV3`) fixed it for `W4A4` while `W4A8` preferred FP32 `P@V`. Test against your target GPU's tensor-core accumulator precision.
- **Large verify trees (`N=12, 16`) & 2-branch trees (`D1c`):** Rejected because `goss` lacked a `TILE_N=16` decode kernel and ran sequential GQA branches; revisit if your runtime has a native masked tree-attention kernel.
