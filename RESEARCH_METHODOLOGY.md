# Research Methodology — a reusable optimization and falsification loop

This document extracts the experimental process developed during the Goss project so it can be applied to **any GPU architecture, memory hierarchy, or model family**—especially when collaborating with AI coding agents under tight hardware constraints.

---

## 1. The Core Loop

```text
  1. Hardware Profile & Roofline Ceilings
        │
        ▼
  2. Numerical Baseline & Negative Controls
        │
        ▼
  3. Steady-State Measurement Protocol (with Telemetry)
        │
        ▼
  4. Rank Bottlenecks by Amdahl Share & Theoretical Ceiling
        │
        ▼
  5. Test One Isolated Hypothesis (ABBA / Paired)
        ├──► Pass parity + beat noise floor ──► Promote & Record Finding
        └──► Fail parity / ceiling / noise  ──► Record Rejection Reason & Reopen Rule
```

---

## 2. Six Rules That Prevented Wasted Weeks

### Rule 1: Estimate the theoretical ceiling before writing kernel code
Before optimizing an operator or building a speculative drafter, compute two numbers:
1. **Amdahl share:** What fraction of end-to-end step time does this target actually take? (Example: micro-fusing 6 small decode ops capped at `1.5–1.9%`, inside the `3%` run-to-run noise floor; logits D2H was `<0.4%` while single-threaded CPU sampling took `30–94%` on pure `top-p`.)
2. **Bandwidth / compute ceiling:** How many bytes or MACs does the proposed scheme touch? (Example: a 3-bit self-drafter still had to read `8.68 GiB/tok`, making it mathematically slower than a dedicated small drafter.)

### Rule 2: Numerical correctness and negative controls precede speed
Never interpret a speedup without bit-exact or KLD/PPL parity against a trusted reference, and **always run negative controls**:
- Verify your harness fails on all-zero outputs and 1-token prompt/weight mutations.
- On power-capped GPUs, broken kernels producing garbage/saturated activations can lower dynamic switching power, raise boost clocks, and *look faster* (`gdn_fdot2` looked `1.082×` faster while producing wrong numbers).
- On undervolted GPUs, silent numerical flips can occur *without* crashes or driver errors (`-95 mV` on RX 6800 flipped output logit hashes cleanly with zero `dmesg` errors).

### Rule 3: Measure steady state under logged hardware telemetry
Stateful inference engines (paged KV caches, allocator arenas, dynamic GPU clocks) make naive benchmarks misleading:
- **Warmup matters:** In our Goss paged-KV experiment, `warmup=2` after pool reset measured cold pool refill (`85.0 tok/s`) rather than steady state (`77.7 tok/s`), a `6–10%` distortion. On our system `warmup >= 320` (or full multi-turn steady-state sessions) eliminated this bias; other engines and allocators should measure their own pool/cache stabilization curve and establish an appropriate steady-state criterion.
- **Record full condition lines:** Every throughput number needs populated context length, active working-set size, KV pool size, batch/verify width `N`, KV/weight/activation precision, and the exact prompt/corpus (long-context paging misses depend on sequence structure, not just length).
- **Log clocks, power, and temperature (`0.2 s` polling):** On TDP-capped cards, sub-`3%` deltas require same-session alternating **ABBA** runs to control thermal/clock drift.

### Rule 4: Validate evaluation benchmarks before trusting them to rank models
An evaluation corpus can pass zero n-gram overlap and still break ranking:
- **Treat unexpected non-monotonicity as an investigation trigger:** Higher-precision references do not mathematically guarantee lower KLD on every input or tensor substitution. However, unexpected non-monotonic behavior under increasing numerical precision is an **investigation trigger**: establish whether it arises from implementation errors, mismatched references, experimental confounds, numerical interactions, or genuine workload-dependent behavior before deciding whether to retain or retire the benchmark (as occurred with `json_real_2k`).
- **Use matched-tail scoring across context lengths:** Comparing single 128-token slices at different positions confounds text difficulty with context length. Always score the exact same trailing token window (`--match-tail 128000 --score-len 512`) across prefix lengths.
- **Quarantine retired benchmarks in code:** Once a benchmark is retired with a documented cause, enforce quarantine checks in the evaluation CLI and stats helper so retired benchmarks fail hard if invoked.

### Rule 5: Keep artifact identity unambiguous
If two model variants can look identical at the header/filename level, evaluation tools will eventually mix them up. Embed explicit format metadata in binary headers (`goss` v2 `trunk_encoding`) and require `--trunk` / container self-identification checks before loading weights.

### Rule 6: Preserve negative results with *why* they failed
A bare "X was slower" is ambiguous when moving to new hardware. Record:
- **Classification:** hardware-constrained, numerical degradation, economically insignificant (Amdahl ceiling), implementation-bound, or inconclusive.
- **Quantitative evidence** and **explicit reopen criteria** (e.g., "revisit FP8 indexer only on hardware with native FP8 dot instructions").
