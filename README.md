# Goss Research — empirical LLM inference optimization on one AMD RX 6800 (RDNA2, gfx1030)

An open research corpus on **LLM inference optimization under a hard VRAM and memory-bandwidth budget**: what was measured, how it was measured, which conclusions transfer to other GPUs and models, and which ones did not survive scrutiny. The measurements come from fitting a 27-billion-parameter hybrid LLM (`RadixArk/DaisyRose-27B`, 48 Gated DeltaNet + 16 GQA layers, a finetune of `Qwen/Qwen3.8-27B`) into `16 GiB` of VRAM on one AMD Radeon RX 6800 (`gfx1030`, RDNA2, HIP/ROCm). Across the repository this covers `32` indexed experiments, `6` archived branch and deep-dive reports, `8` sanitized evaluation/calibration corpora, certification result JSONs, and `0.2 s` hardware telemetry CSVs.

It is written for researchers, GPU performance engineers and AI agents who want the **method** rather than this particular implementation: a reusable optimization and falsification loop, portability-tagged findings, a negative-results registry, a benchmark-pitfall audit trail, provenance-tagged datasets, and an `R0–R4` reproducibility rubric. Numbers carry their conditions, rejected approaches keep their reopen criteria, and measured claims are kept separate from unverified hypotheses.

**The three Goss publications**

- **Engine (the implementation these measurements came from):** [`AgentAtelier/goss-rdna2`](https://github.com/AgentAtelier/goss-rdna2) — C++20/HIP runtime, `.goss` packers, evaluation suite, OpenAI-compatible HTTP server.
- **This repository (the research corpus):** methodology, portability-tagged findings, negative results, measurement pitfalls and sanitized data.
- **Model bundle (Apache-2.0):** [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`v0.5` GPTQ `W4_G256` trunk + `W4_H1024` head + `DFlash2` drafter).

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
| [Artifact Provenance Audit](AUDIT_ARTIFACT_PROVENANCE_20261208.md) | Which of the three 27B packs sits behind each published number, and what still needs a digest |
| [`ai/START_RESEARCH.md`](ai/START_RESEARCH.md) | Drop-in transfer prompt for starting an investigation on another GPU or model |
| [`data/`](data/) & [`archive/`](archive/) | [Certification guide](data/certification_20261207/README.md), JSONs, `0.2 s` telemetry CSVs, branch archives, and the [third-party `llamaperf-bench` measurement](data/llamaperf_20261208/README.md) |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation metadata |

## Acknowledgments

This corpus was produced through iterative human–AI collaborative engineering and builds on open-source work from [`llama.cpp`](https://github.com/ggml-org/llama.cpp), AMD ROCm/HIP, the `Qwen` family, [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), `GPTQ`, `DFlash2`, and `FlashAttention`. See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for licensing details.
