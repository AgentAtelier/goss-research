# Reproducibility — `R0–R4` rubric, `experiments.jsonl` schema and worked example

Not every historical measurement in a fast-moving systems project can be re-run bit-for-bit on day one, especially when 50+ GB upstream checkpoints or legacy development trees are involved. Instead of over-claiming full reproducibility, we classify individual experiments and artifacts on an **`R0–R4`** scale:

| Level | Meaning | What Is Required |
|---|---|---|
| **R0 — Documented** | Result and methodology preserved | Markdown report + conditions recorded; raw binary probes or legacy scripts local-only |
| **R1 — Auditable** | Published evidence supports independent analysis | Raw JSON metrics, `0.2 s` telemetry CSVs, or HSACO audit tables published in `data/` |
| **R2 — Repeatable** | Public execution commands & inputs available | Public harnesses (`goss/eval/`, `goss/presets/`) + downloadable models/datasets |
| **R3a — Clean-Environment Verified** | Verified internally from a clean checkout | Passes inside a fresh `git archive` export with zero workspace state |
| **R3b — Independently Reproduced** | Independently verified by a third party | Confirmed by an external contributor on matching hardware |
| **R4 — Transferred** | Method validated on a different GPU or model | Open invitation for contributors using [`PORTING_GUIDE.md`](PORTING_GUIDE.md) |

---

## 1. Repeatability by Individual Experiment / Artifact

- **CPU contracts, HSACO `SCR=0` gate, packer unit suite, `--dry-run` ledger (`goss`):** **R3a** (clean-checkout verified without a GPU or 27B weights).
- **`GossSampler` CPU fast-path (`d5_4_goss_sampler_fastpath_20261207`):** **R3a** for `goss-sampler-test` / `-san` (`28/28` checks); **R0** for the `[8, 135400]` external logit dump benchmark.
- **Published sanitized corpora (`data/corpora/`):** **R2** (`corpus_ext_131k_ids.csv`, `calib_md_32x2048.bin`, `prose_2k.bin`, `math_real_2k.bin`, `if_holdout.jsonl`, `needle_*_clean_ids.csv` + [`build_clean_needles.py`](tools/build_clean_needles.py)). Note: original certification needle runs used the historical workspace needle files, not the sanitized `needle_*_clean_ids.csv` replacements.
- **Flagship `a4-dflash` GPTQ pack (`followup_pack_v05_w4h1024_20261208`):** **R2** for KLD on `corpus_ext_131k`, `prose_2k`, `math_real_2k`, and live HTTP throughput on RX 6800 using [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800) (`code_2k.bin` and `hellaswag_val_full.txt` are not redistributed here, making those sub-checks **R1** unless supplied locally).
- **Third-party `llamaperf-bench` paired measurement (`llamaperf_bench_paired_20261208`):** **R2** (public client `1.1.0` with recorded SHA-256, engine at released commit `2c4dab7`, bundle pinned to revision `f8ee8e40...`, and both arms' raw client outputs plus `0.5 s` telemetry published in [`data/llamaperf_20261208/`](data/llamaperf_20261208/README.md)). **`R3b` is not claimed:** it was executed by this project using a third-party client, which is a check on our harness, not an independent reproduction.
- **Artifact provenance audit (`artifact_provenance_audit_20261208`):** **R1** (`16 MiB` chunk manifests and `chunk_diff.json` published in [`data/llamaperf_20261208/artifact_diff/`](data/llamaperf_20261208/artifact_diff/chunk_diff.json); CPU-only, no evaluation re-run).
- **`nl4-precision`, `vnext`, `mallard`, `oracle`, `a4-mtp`, `minimal` certification runs (`win1`–`win4`):** **R1** (raw JSONs, `0.2 s` telemetry CSVs, HumanEval `responses.jsonl`, and anonymized GPQA `per_item_metrics.jsonl` are published in [`data/certification_20261207/`](data/certification_20261207/), while their non-flagship `.goss` / `.g2ml` / `.g2mt` packs are not hosted on Hugging Face and must be rebuilt from upstream BF16 weights).
- **Historical `v1`/`v2` deep dives (`PR1`–`PR6`, `D1`–`D6`, `Stage 1`–`4`, `Quality Gate A`, `Step 1`):** **R1** (for entries with JSONs in [`data/historical_v1/`](data/historical_v1/)) or **R0** (for markdown-only entries in [`archive/`](archive/)).

---

## 2. `experiments.jsonl` Schema & Field Reference

Each line in [`experiments.jsonl`](experiments.jsonl) is one JSON object with these fields:

| Field | Type / Values | Meaning |
|---|---|---|
| `experiment_id` | `string` | Unique identifier (`<topic>_YYYYMMDD`) |
| `date` | `YYYY-MM-DD` | Date recorded |
| `category` | `string` | `quantization \| kernels \| memory \| speculation \| long_context \| evaluation \| serving \| hardware \| audit \| certification` |
| `hypothesis`, `hardware`, `model`, `baseline` | `string` | Exact question tested, hardware envelope (`197 W / -75 mV` or `215 W`), target model, and comparator |
| `metrics` | `object` | Key numeric outcomes with explicit units in keys (`tok_s`, `kld`, `mib`, `gb_s`, `pct`, `mv`, `rel_l2`) |
| `verdict` | `positive \| negative \| mixed` | Outcome relative to the pre-stated gate |
| `reproducibility` | `R0 \| R1 \| R2 \| R3a \| R3b \| R4` | Repeatability classification from the table above |
| `portability` | `string` | Scope tag (`General`, `RDNA2`, `RX 6800`, `Model`, `Implementation`) |
| `report`, `raw_data` | `string` | Primary markdown report and raw JSON/CSV/report path inside this repository |
| `superseded_by` | `string \| null` | Later `experiment_id` that replaced this configuration, or `null` |
| `engine_rev`, `artifact_sha256` | `string \| null` *(optional)* | Applicable `goss` git commit / packed trunk SHA-256 when pinned |

---

## 3. Worked End-to-End Example (Public Repositories Only)

This example reproduces the GPU-free verification, dataset overlap audit, `--dry-run` VRAM ledger check, and (if an RX 6800 is present) a sanitized 64K needle retrieval test using only public repositories:

```bash
# 1. Clone both public repositories side by side
git clone https://github.com/AgentAtelier/goss-rdna2.git goss
git clone https://github.com/AgentAtelier/goss-research.git

# 2. Install Python dependencies (NumPy for build/audit + HF/eval tools)
pip install -r goss/requirements-eval.txt

# 3. GPU-free build, CPU+ASan suites, 185/185 HSACO check, and release gate
env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION= \
  make -C goss -j"$(nproc)" all check release-check

# 4. Verify 0 shared 16-grams across published calibration & eval corpora
python3 goss/tools/audit_datasets.py \
  --research-root goss-research \
  --out ./dataset_manifest.json

# 5. Download & verify the pre-packed flagship GPTQ bundle (~15.1 GB)
hf download AgentAtelier/Qwen3.8-27b-rx6800 --local-dir ./goss-hf-bundle
(cd ./goss-hf-bundle && sha256sum -c SHA256SUMS.txt)

mkdir -p goss/models/trunks goss/models/drafters goss/models/tokenizers
mv ./goss-hf-bundle/daisyrose-27b-w4h1024-p1g.goss goss/models/trunks/
mv ./goss-hf-bundle/dflash2-qwen38-27b-w4g256-p1g.g2dm goss/models/drafters/
mv ./goss-hf-bundle/daisyrose-27b-tokenizer.json \
   ./goss-hf-bundle/p1g-eu-token-remap-135400.bin goss/models/tokenizers/

# 6. Audit goss-research including full token decoding
python3 goss-research/tools/audit_research_repo.py \
  --tokenizer goss/models/tokenizers/daisyrose-27b-tokenizer.json \
  --remap goss/models/tokenizers/p1g-eu-token-remap-135400.bin

# 7. GPU-free --dry-run ledger validation for a4-dflash
(cd goss && ./presets/launch.sh a4-dflash --dry-run)

# 8. (Optional, RX 6800 GPU required) Run sanitized 64K needle probe + speed check
(cd goss && ./bin/goss-eval \
  --model models/trunks/daisyrose-27b-w4h1024-p1g.goss \
  --trunk w4 --prefill-a4 all --prefill-pv auto \
  --needles --needle-64k ../goss-research/data/corpora/needle_64k_clean_ids.csv)
```
