# Goss Research — Empirical Corpus & Methodology for Hardware-Specialized LLM Inference

An open empirical research corpus, failure registry, dataset collection, and reusable AI-assisted optimization methodology built while fitting a 27-billion-parameter hybrid LLM (`DaisyRose-27B`, 48 Gated DeltaNet + 16 GQA layers) onto a single AMD Radeon RX 6800 (`gfx1030`, 16 GiB VRAM).

> **How to use this repository:** This is **not** a production inference framework and is **not recommended for daily use** without strong systems/GPU expertise or an AI coding assistant. Its primary value is the **transferable methodology**, **portability-tagged findings**, **negative results**, **measurement pitfalls**, and **raw experimental data** that a researcher or AI agent can adapt to any GPU or model.

- **Engine Implementation:** [`AgentAtelier/goss`](https://github.com/AgentAtelier/goss) (C++20/HIP runtime, packers, evaluation suite, HTTP server)
- **Pre-Packed Flagship Model (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`v0.5 + W4_H1024` v2 trunk + `DFlash2` drafter)

![Quantization and long-context quality](figures/quality_vs_vram.svg)

## Start Here (For Researchers & AI Agents)

- **Giving this to an AI for a new GPU/model?** Start with the ready-to-use prompt in [`ai/START_RESEARCH.md`](ai/START_RESEARCH.md), [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md), [`PORTING_GUIDE.md`](PORTING_GUIDE.md), and [`HARDWARE_PROFILE_TEMPLATE.md`](HARDWARE_PROFILE_TEMPLATE.md).

## Sub-Pages & Repository Map

| Document / Path | Contents |
|---|---|
| **[Research Methodology](RESEARCH_METHODOLOGY.md)** | Transferable evidence-driven optimization loop (roofline -> parity -> steady state -> falsification) |
| **[GPU Porting Guide](PORTING_GUIDE.md)** | What to measure first on another GPU, which RX 6800 assumptions to discard, what to revisit |
| **[Hardware Profile Template](HARDWARE_PROFILE_TEMPLATE.md)** | Fillable 1-page characterization sheet for starting on a new target GPU |
| **[Empirical Findings](FINDINGS.md)** | Distilled findings tagged by portability (`General`, `RDNA2`, `RX 6800`, `Model`, `Implementation`) |
| **[Negative Results](NEGATIVE_RESULTS.md)** | Rejected approaches with root-cause classifications (`hardware`, `numerical`, `economic`, `impl`) |
| **[Measurement Pitfalls](MEASUREMENT_PITFALLS.md)** | Benchmark audit trail: warmup bias, clock mirages, `-95 mV` silent bit flips, quarantined benchmarks |
| **[Reproducibility](REPRODUCIBILITY.md)** | `R0–R4` rubric and zero-GPU verification instructions |
| **[Datasets & Provenance](DATASETS.md)** | Clean-room corpora, clean-room needle probes, upstream evals, and licensing inventory |
| **[`experiments.jsonl`](experiments.jsonl)** | Machine-readable index of decisive positive, negative, and superseded experiments |
| **[`ai/START_RESEARCH.md`](ai/START_RESEARCH.md)** | Drop-in transfer prompt for starting an investigation on another GPU or model |
| **[`data/`](data/)** & **[`archive/`](archive/)** | Certification JSONs, `0.2 s` telemetry CSVs, historical records, and branch/deep-dive archives |

## Acknowledgments

This corpus was produced through iterative human–AI collaborative engineering and depends heavily on open-source foundations from [`llama.cpp`](https://github.com/ggml-org/llama.cpp), AMD ROCm/HIP, the `Qwen` family, [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), `GPTQ`, `DFlash2`, and `FlashAttention`. See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for licensing details.
