# Goss Research — Empirical Corpus & Methodology for Hardware-Specialized LLM Inference

An open empirical research corpus, failure registry, sanitized dataset collection, and reusable optimization methodology built while fitting a 27-billion-parameter hybrid LLM (`RadixArk/DaisyRose-27B`, 48 Gated DeltaNet + 16 GQA layers) onto a single AMD Radeon RX 6800 (`gfx1030`, 16 GiB VRAM). Across the repository this covers `30` indexed experiments, `6` archived branch and deep-dive reports, `8` sanitized evaluation/calibration corpora, certification result JSONs, and `0.2 s` hardware telemetry CSVs.

Its primary value is the **transferable methodology**, **portability-tagged findings**, **negative results**, **measurement pitfalls**, and **raw experimental data** that a researcher or AI agent can adapt to another GPU or model.

- **Engine Implementation:** [`AgentAtelier/goss`](https://github.com/AgentAtelier/goss) (C++20/HIP runtime, packers, evaluation suite, HTTP server)
- **Pre-Packed Flagship Model (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`v0.5` GPTQ `W4_G256` trunk + `W4_H1024` head + `DFlash2` drafter)

## Start Here (For Researchers & AI Agents)

- **Applying this methodology to a different GPU or model?** Start with [`ai/START_RESEARCH.md`](ai/START_RESEARCH.md), [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md), [`PORTING_GUIDE.md`](PORTING_GUIDE.md), and [`HARDWARE_PROFILE_TEMPLATE.md`](HARDWARE_PROFILE_TEMPLATE.md).
- **Non-overlap scope:** Published calibration and evaluation corpora were audited for zero shared 16-grams between calibration and evaluation sets ([`DATASETS.md`](DATASETS.md)), which checks calibration/evaluation separation rather than base-model pretraining contamination.

## Terminology

| Term | Meaning |
|---|---|
| `P1G-EU` | Pruned 135,400-token vocabulary subset of DaisyRose-27B's 248,320-token vocabulary |
| `NL4` | 4-bit 16-entry non-uniform INT8 Lloyd-Max codebook weight format (`Nl4I8G256`) |
| `H1024` | 1,024-element Walsh-Hadamard rotation applied to `lm_head` before `W4_G256` quantization |
| `MALL` | AMD RDNA2 128 MiB Infinity Cache (Memory Attached Last-Level) |
| `SAM` | Suffix-automaton prompt/history n-gram draft matcher |
| `PV1` / `PV3` | GQA `P@V` precision modes: exact FP32 (`PV1`) vs power-of-2 tile-rescaled FP16 (`PV3`) |

## Repository Map

| Document / Path | Contents |
|---|---|
| [Research Methodology](RESEARCH_METHODOLOGY.md) | Transferable evidence-driven optimization loop (roofline -> parity -> steady state -> falsification) |
| [GPU Porting Guide](PORTING_GUIDE.md) | What to measure first on another GPU, which RX 6800 assumptions to discard, GPU-free tools |
| [Hardware Profile Template](HARDWARE_PROFILE_TEMPLATE.md) | Fillable 1-page characterization sheet for starting on a new target GPU |
| [Empirical Findings](FINDINGS.md) | Distilled findings tagged by portability (`General`, `RDNA2`, `RX 6800`, `Model`, `Implementation`) |
| [Negative Results](NEGATIVE_RESULTS.md) | Rejected approaches with root-cause classifications (`hardware`, `numerical`, `economic`, `impl`) |
| [Measurement Pitfalls](MEASUREMENT_PITFALLS.md) | Benchmark audit trail: warmup bias, clock mirages, `-95 mV` silent bit flips, quarantined benchmarks |
| [Reproducibility](REPRODUCIBILITY.md) | `R0–R4` rubric, `experiments.jsonl` schema, and a worked public-repo reproduction example |
| [Datasets & Provenance](DATASETS.md) | Sanitized corpora, retrieval probes, upstream evals, decode snippet, and licensing inventory |
| [Related Work](RELATED_WORK.md) | Literature and open-source foundations (GDN, GPTQ, Hadamard, DFlash2, MLA, SAM) |
| [`experiments.jsonl`](experiments.jsonl) | Machine-readable index of decisive positive, negative, and superseded experiments |
| [`ai/START_RESEARCH.md`](ai/START_RESEARCH.md) | Drop-in transfer prompt for starting an investigation on another GPU or model |
| [`data/`](data/) & [`archive/`](archive/) | [Certification guide](data/certification_20261207/README.md), JSONs, `0.2 s` telemetry CSVs, and branch archives |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation metadata |

## Acknowledgments

This corpus was produced through iterative human–AI collaborative engineering and builds on open-source work from [`llama.cpp`](https://github.com/ggml-org/llama.cpp), AMD ROCm/HIP, the `Qwen` family, [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), `GPTQ`, `DFlash2`, and `FlashAttention`. See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for licensing details.
