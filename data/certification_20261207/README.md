# Certification Dataset Guide (`2026-12-07` / `2026-12-08`)

All measurements in this directory were captured on a single AMD Radeon RX 6800 (`gfx1030`) under the reference **`197 W / -75 mV`** power/voltage envelope with `0.2 s` sysfs telemetry logging.

## Directory Contents

| Path | Scope | Notes |
|---|---|---|
| `win1/` + `win1_telemetry.csv` | Engine 2K KLD, 64K matched-tail KLD, 64K/128K needles, prefill & `N=1/4/8` speed matrix | Earlier RTN W4 packs (`a4_dflash`, `vnext`), `nl4-precision`, `oracle`, `mallard` |
| `win2/` + `win2_telemetry.csv` | Paired HellaSwag (`N=500` tasks, `2,000` continuations) + McNemar comparisons | `nl4-precision`, `vnext`, `a4-dflash` (RTN pack); raw `hellaswag_val_full.txt` omitted |
| `win3/` + `win3_telemetry.csv` | Live HTTP contract, greedy SHA-256 parity, and `/health` snapshots across all 7 presets | `a4-dflash` (RTN pack), `a4-mtp`, `mallard`, `vnext`, `oracle`, `nl4-precision`, `minimal` |
| `win4/` | HumanEval (`164` tasks, `a4_humaneval`), paired 30-item IFBench (`a4` vs `nl4`), paired 30-item GPQA (`a4` vs `nl4`) | HumanEval includes `responses.jsonl` (`161/164`); IFBench includes `summary.json`; GPQA includes `summary.json`, `paired_a4_vs_nl4.json`, and anonymized `per_item_metrics.jsonl` (raw GPQA text & choice letters omitted) |
| `followup_pack_ab/` | GPTQ `v0.5 + W4_H1024` pack A/B (`goss_eval`, HellaSwag `N=500`, `telemetry.csv`) | This is the `W4` GPTQ pack hosted on Hugging Face (`AgentAtelier/Qwen3.8-27b-rx6800`). HumanEval, IFBench, and GPQA have not yet been rerun on this pack |
| `nl4_rebuild_stage3b_results.json` | `NL4-I8-G256` 64-layer `nosq_gptq` verification | Confirms `0.0539` 2K KLD vs `W4` |
| `branch4_clocks_final_20261207.csv`, `branch5_clocks_20261207.csv` | `0.2 s` telemetry logs for `vnext` `128K`/`262K` MLA and HTTP API contract tests | Supports [`BRANCH4_SPECULATION_AND_VNEXT.md`](../../archive/BRANCH4_SPECULATION_AND_VNEXT.md) and [`BRANCH5_FRONTEND_SERVER_AND_API.md`](../../archive/BRANCH5_FRONTEND_SERVER_AND_API.md) |

## Unavailable Artifacts

- Non-flagship runtime packs (`nl4-precision`, `vnext`, `mallard`, `oracle`, earlier RTN `W4` packs) and `code_2k.bin` / `hellaswag_val_full.txt` are not hosted directly in this repo or on Hugging Face; see [`../../REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md) and [`../../DATASETS.md`](../../DATASETS.md) for per-artifact availability.
