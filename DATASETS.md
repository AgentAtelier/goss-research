# Datasets & Provenance — sanitized corpora and licensing inventory

This repository separates **publication-safe (sanitized) corpora** from **upstream public benchmarks** and **hashes-only historical artifacts**. Here, "publication-safe" / "sanitized" means private workspace files and paths were removed — not that all underlying text was independently authored from scratch.

Token files use the `P1G-EU` compact vocabulary (`0..135399`). To interpret or decode these token IDs, download the binary remap table and tokenizer from [`AgentAtelier/Qwen3.8-27b-rx6800`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800):
- Remap table: [`p1g-eu-token-remap-135400.bin`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800/resolve/main/p1g-eu-token-remap-135400.bin) (`uint32[135400]`, `541,600 B`, SHA-256 `61a9fb09d0b59375c007dbc5df0c2b2c5b94343e6c9c52b0428072d7e766dc9c`)
- Tokenizer: [`daisyrose-27b-tokenizer.json`](https://huggingface.co/AgentAtelier/Qwen3.8-27b-rx6800/resolve/main/daisyrose-27b-tokenizer.json) (`12,809,320 B`, SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`)

---

## 1. Publication-Safe (Sanitized) Corpora in `data/corpora/`

| Artifact | Role | Tokens / Items | License & Source | SHA-256 |
|---|---|---:|---|---|
| [`calib_md_32x2048.bin`](data/corpora/calib_md_32x2048.bin) | Calibration (`NL4` GPTQ) | `65,536` (`32 × 2048`) | MIT (`llama.cpp` + `goss` code/docs) + Public Domain (Sherlock Holmes) + original authored math prose | `a9c42adbdf501de3bfeb71b00dff0a5521284f59f256f5b33511a3bd871e536f` |
| [`corpus_ext_131k_ids.csv`](data/corpora/corpus_ext_131k_ids.csv) | Active Long-Ctx KLD/PPL | `131,072` | 100% MIT (`llama.cpp` `src/`/`tools/`/`docs/`) + Public Domain (Sherlock Holmes #1661), alternating 256-tok blocks; use `--match-tail 128000 --score-len 512` | `8e8d30f436bfe44f53dbd27dc6bfb908e8d428ed0c53fef6a537882d15202707` |
| [`prose_2k.bin`](data/corpora/prose_2k.bin) | Active 2K KLD/PPL (Prose) | `2,048` | Public Domain (Sherlock Holmes, *"A Scandal in Bohemia"*, Gutenberg #1661) | `3a4da64caa0ccf2a0c0c1154c4a1af6d35e3a583145ab7be611e02815d8eb8b1` |
| [`math_real_2k.bin`](data/corpora/math_real_2k.bin) | Active 2K KLD/PPL (Math) | `2,048` | CC-BY-4.0 (original authored natural-language math proofs & derivations) | `7e589949d2fa6f9de015b95cad7cad4fbe07068350c3bbdfd73153ae16505a2b` |
| [`if_holdout.jsonl`](data/corpora/if_holdout.jsonl) | Instruction-Following Holdout | `60` prompts | CC-BY-4.0 (original deterministic constraint prompts `ih01`–`ih60`) | `41313e015216369dce0a2b04ee1fc5a3eefdb0f9cd534826143ff278df413a04` |
| [`needle_27k_clean_ids.csv`](data/corpora/needle_27k_clean_ids.csv) + [`probes.json`](data/corpora/needle_27k_clean_probes.json) | Sanitized Retrieval (`27K`, 3 depths) | Generated via [`build_clean_needles.py`](tools/build_clean_needles.py) | MIT (`llama.cpp`) + Public Domain (Sherlock Holmes) — sanitized replacement for workspace-scraped `needle_27k` | Recorded in `probes.json` |
| [`needle_64k_clean_ids.csv`](data/corpora/needle_64k_clean_ids.csv) + [`probes.json`](data/corpora/needle_64k_clean_probes.json) | Sanitized Retrieval (`64K`, 5 depths) | Generated via [`build_clean_needles.py`](tools/build_clean_needles.py) | MIT (`llama.cpp`) + Public Domain (Sherlock Holmes) — sanitized replacement for workspace-scraped `needle_64k` | Recorded in `probes.json` |
| [`needle_128k_clean_ids.csv`](data/corpora/needle_128k_clean_ids.csv) + [`probes.json`](data/corpora/needle_128k_clean_probes.json) | Sanitized Retrieval (`128K`, 5 depths) | Generated via [`build_clean_needles.py`](tools/build_clean_needles.py) | MIT (`llama.cpp`) + Public Domain (Sherlock Holmes) — sanitized replacement for workspace-scraped `needle_128k` | Recorded in `probes.json` |

- **Non-overlap scope:** `calib_md_32x2048.bin` and `calib_tokens_32x2048.bin` share **0 contiguous 16-grams** with `corpus_ext_131k`, `code_2k`, `prose_2k`, and `math_real_2k`. This checks calibration-vs-evaluation separation only; it does not demonstrate absence of pretraining contamination in the upstream base model.
- **Sanitized needle caveat:** Reported certification needle scores (`10/10` at 64K+128K) were measured on the original historical needle files (`needle_64k`, `needle_128k`). Passing scores on those originals do not automatically certify the sanitized `needle_*_clean_ids.csv` replacements, which must be run independently.

### Decoding `P1G-EU` Token Corpora to Text (For Other Models & Tokenizers)

```python
import json, struct
from pathlib import Path
import numpy as np

tok = json.loads(Path("daisyrose-27b-tokenizer.json").read_text(encoding="utf-8"))
remap = struct.unpack("<135400I", Path("p1g-eu-token-remap-135400.bin").read_bytes())
id_to_tok = {v: k for k, v in tok["model"]["vocab"].items()}
for at in tok.get("added_tokens", []):
    id_to_tok[int(at["id"])] = at["content"]

# Load either a .bin (int32) or *_ids.csv file
ids = np.fromfile("data/corpora/prose_2k.bin", dtype="<i4")
text = "".join(id_to_tok.get(remap[i], "") for i in ids)
text = text.replace("\u0120", " ").replace("\u010a", "\n").replace("\u0109", "\t")
print(text[:500])
```

---

## 2. Upstream Benchmarks (Fetch Upstream; Scores & Anonymized Metrics Published)

| Benchmark | Upstream Source | What We Publish Here | Policy Note |
|---|---|---|---|
| **HumanEval (`164`)** | `openai/openai_humaneval` (MIT) | Runner in `goss/eval/` + [`summary.json`](data/certification_20261207/win4/a4_humaneval/summary.json) & [`responses.jsonl`](data/certification_20261207/win4/a4_humaneval/responses.jsonl) | Fetch dataset via `datasets` / upstream repo |
| **IFBench (`300` / `30`-item slice)** | `allenai/IFBench` | Runner in `goss/eval/` + [`a4_ifbench_30/summary.json`](data/certification_20261207/win4/a4_ifbench_30/summary.json) & [`nl4_ifbench_30/summary.json`](data/certification_20261207/win4/nl4_ifbench_30/summary.json) | Official verifier invoked via `--ifbench-dir` |
| **HellaSwag (`10,042` / `N=500` paired)** | `Rowan Zellers et al. HellaSwag` (MIT) | [`win2/*_results.json`](data/certification_20261207/win2/) & [`compare_*.json`](data/certification_20261207/win2/) | Raw 7.7 MB `hellaswag_val_full.txt` omitted (`sha256: d572539320eb2050e858ca34b495bbe2103e3b3f1391a9c3bcdf215b0bb93bd1`) |
| **GPQA Diamond (`198` / `30`-item slice)** | `fingertap/GPQA-Diamond` (`test` split, pre-formatted A–D derivative of `Idavidrein/gpqa`) | Aggregate scores, paired McNemar stats, and anonymized per-item telemetry ([`a4_gpqa_30/summary.json`](data/certification_20261207/win4/a4_gpqa_30/summary.json), [`a4_gpqa_30/per_item_metrics.jsonl`](data/certification_20261207/win4/a4_gpqa_30/per_item_metrics.jsonl), [`nl4_gpqa_30/summary.json`](data/certification_20261207/win4/nl4_gpqa_30/summary.json), [`nl4_gpqa_30/per_item_metrics.jsonl`](data/certification_20261207/win4/nl4_gpqa_30/per_item_metrics.jsonl), [`paired_a4_vs_nl4.json`](data/certification_20261207/win4/paired_a4_vs_nl4.json)) | **Raw GPQA question text, model completions, and choice letters are excluded** to respect benchmark canary protection |

---

## 3. Hashes-Only Historical & Quarantined Datasets (Not Redistributed Raw)

The following token files are **not** included raw in `data/corpora/`—either because they scraped private workspace paths (`needle_*` originals, `code_2k`, `calib_v06`, `corpus_64k_v1`), contain regional/mixed blocks (`calib_tokens_32x2048`), or are retired evaluation benchmarks:

| Dataset ID | Status | SHA-256 | Why Not Redistributed Raw |
|---|---|---|---|
| `calib_tokens_32x2048` | Active (`v0.5` Calib) | `a64f0c98abab4f12a37658868530e6258263262ad7ac212bb9b71416583cc4a4` | Omitted raw for hygiene; `calib_md_32x2048.bin` is published sanitized |
| `code_2k` | Active (2K KLD) | `996d50178261d98485c12ccff5de07660f2cac5a880a46141e8ac3fafac393a0` | Historical binary contains a single local workstation path literal in a Python snippet; hash preserved for audit |
| `needle_27k` (orig) | Retrieval-only | `400058cddaf35def8fdac93f39f43a2097ccbab89c2a8502d97138c4250d355d` | Original haystack scraped private workspace files; replaced by `needle_27k_clean_ids.csv` |
| `needle_64k` (orig) | Retrieval-only | `af623747312ea80df24fb4df1e06ed56ac525c381a2193ddd1095e64d3f3f08b` | Replaced by `needle_64k_clean_ids.csv` |
| `needle_128k` (orig) | Retrieval-only | `796ada5a5db28cd93deef7d89b950f67c7deec88cae6f14e73b793e45c6cff69` | Replaced by `needle_128k_clean_ids.csv` |
| `json_real_2k` | Quarantined | `1a55c15ef20f559a06a90cb202d6f58c4534299fe0a4a9069b0130b2f20dde5c` | Non-monotonic precision ranking + contained local build paths |
| `json_tool_2k` | Quarantined | `12bdb404eb10c351ab205285eec5b20ef0b0d9f7ef3bd7e29b51f47f08109f34` | Retired synthetic domain |
| `math_cot_2k` | Quarantined | `ae14138d8056bfd80f2ed819c24a335cfa0efe46d3829ba3cb9a474a01d0970a` | Retired synthetic CoT domain (replaced by `math_real_2k`) |
| `calib_v06_64x512` | Quarantined | `dda43254b3ec151c299159200bfb3a018d162b3c2ccaa57d098ce973e9ca48dc` | `seq_len=512` corrupts GDN Hessians + contained workspace paths |
| `corpus_64k_v1` | Quarantined | `4a331283af22ee72b702ec0f89dd43f7fa38ec792fdc846375d59c9cf362ae59` | Superseded by `corpus_ext_131k` + contained workspace paths |
| `code24_holdout` | Quarantined | — | Retired ceiling-saturated (`24/24`) legacy coding slice |
