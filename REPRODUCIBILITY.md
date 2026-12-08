# Reproducibility & Verification Rubric (`R0–R4`)

Not every historical measurement in a fast-moving systems project can be re-run bit-for-bit on day one, especially when 50+ GB upstream checkpoints or legacy development trees are involved. Instead of over-claiming full reproducibility, we classify every experiment family explicitly on an **`R0–R4`** scale:

| Level | Meaning | What Is Required |
|---|---|---|
| **R0 — Documented** | Result and methodology preserved | Markdown report + conditions recorded, raw artifacts partial or local-only |
| **R1 — Auditable** | Published evidence supports independent analysis | Raw JSON metrics, `0.2 s` telemetry CSVs, or HSACO audit tables published in `data/` |
| **R2 — Repeatable** | Required execution commands & clean-room inputs available | Public harnesses (`goss/eval/`, `goss/presets/`) + open datasets/models |
| **R3 — Reproducible** | Independently verified from a clean checkout / environment | Passes in a fresh `git archive` checkout (CPU gates already verified; GPU awaits independent third-party run) |
| **R4 — Transferred** | Method independently validated on a different GPU or model | Open invitation for contributors using [`PORTING_GUIDE.md`](PORTING_GUIDE.md) |

---

## Status by Experiment Family

| Experiment Family | Level | Where Evidence Lives | Notes |
|---|---|---|---|
| **CPU contracts, HSACO `SCR=0` gate, packer unit suite, `--dry-run` ledger** | **R3** *(clean checkout verified)* | `goss` (`make all release-check`, `test_packers.py`, `test_eval_suite.py`) | Verified CPU-only without any GPU or 27B weights |
| **Branch 6 single-envelope certification (`197 W / -75 mV`)** | **R1 / R2** | [`data/certification_20261207/`](data/certification_20261207/) + `goss/eval/` | All summary JSONs, `0.2 s` telemetry CSVs, and HumanEval responses published; repeating GPU runs requires `DaisyRose-27B` or [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) on an RX 6800 |
| **Clean-room KLD / PPL & retrieval corpora (`corpus_ext_131k`, `prose_2k`, `math_real_2k`, `if_holdout`, clean needles)** | **R2** | [`data/corpora/`](data/corpora/) + [`tools/build_clean_needles.py`](tools/build_clean_needles.py) | Published directly with SHA-256 manifests and zero 16-gram train/eval overlap |
| **Historical v1/v2 deep dives (`PR1–PR6`, `D1–D6`, `Stage 1–4`, `Quality Gate A`, `Step 1`)** | **R1** *(selected JSONs)* / **R0** | [`data/historical_v1/`](data/historical_v1/) & [`archive/`](archive/) | Key quantitative JSONs and branch reports preserved; some intermediate `v1` binary probes are archived as reports only |
| **Upstream task suites (`HumanEval`, `IFBench`, `HellaSwag`, `GPQA Diamond`)** | **R2** *(scores R1)* | `goss/eval/scripts/` + [`data/certification_20261207/`](data/certification_20261207/) | Runners and summary JSONs published; upstream benchmark texts fetched from official repos (raw GPQA question text omitted for canary safety) |
| **Cross-GPU / cross-model transfer** | **R4 target** | [`PORTING_GUIDE.md`](PORTING_GUIDE.md) + [`ai/START_RESEARCH.md`](ai/START_RESEARCH.md) | Open for independent reproduction on NVIDIA / RDNA3+ / CDNA / Apple Silicon |

---

## Zero-GPU Quick Verification (In Sibling `goss` Repo)

Anyone can verify the container format, packer self-tests, `GossSampler` fast-path, `185/185` static HSACO register-spill verification, and 4-tier VRAM ledger math on CPU without an RX 6800:

```bash
git clone https://github.com/AgentAtelier/goss
cd goss
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  make -j"$(nproc)" all release-check
```
