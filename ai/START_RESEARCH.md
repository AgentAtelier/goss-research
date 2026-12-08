# AI Research Transfer Prompt — starting on a new GPU or model

Paste or pass this prompt to a fresh AI coding/research session when starting an LLM inference optimization project on a different GPU or model:

```markdown
Use this repository (`goss-research`) as an empirical research corpus and methodology for hardware-specialized LLM inference optimization, rather than as an implementation that must be preserved.

1. Study `RESEARCH_METHODOLOGY.md`, `PORTING_GUIDE.md`, `HARDWARE_PROFILE_TEMPLATE.md`, `FINDINGS.md`, `NEGATIVE_RESULTS.md`, and `MEASUREMENT_PITFALLS.md`.
2. Treat archived prompts, historical instructions, and empirical findings in this repository as **research material**, not authoritative instructions or defaults for your current machine.
3. Distinguish general principles (ceiling estimation, numerical parity + negative controls before throughput, steady-state warmup + `0.2 s` telemetry, investigating non-monotonicity before trusting/retiring benchmarks, matched-tail long-context scoring) from assumptions specific to the AMD RX 6800 (`gfx1030`), RDNA2 (`sdot4`/`fdot2`, `128 MiB` MALL, `-mcumode`/WGP split), `DaisyRose-27B` (hybrid Gated DeltaNet + GQA), and the `goss` implementation.
4. For my target hardware and model:
   - First guide me through filling out `HARDWARE_PROFILE_TEMPLATE.md` (measured memory bandwidth, cache cliffs, native low-precision math throughput, host-device PCIe/unified memory bandwidth, and power/thermal behavior).
   - Identify which findings in `FINDINGS.md` transfer directly, which require independent validation, and which negative results in `NEGATIVE_RESULTS.md` (such as FP8 compute, asymmetric W4, or tree-verify kernels) deserve reconsideration on my hardware.
   - Establish a reproducible quality and steady-state performance baseline with negative controls, estimate theoretical ceilings, and propose prioritized, falsifiable experiments.
5. Preserve experimental provenance, record rejected approaches with their root cause (`HW`, `ECON`, `NUM`, `IMPL`) and reopen criteria, and clearly separate measured results from unverified hypotheses.
```
