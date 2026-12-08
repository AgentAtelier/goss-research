# `llamaperf_20261208` — independent `llamaperf-bench` measurement of the published bundle

**What this is.** The published Hugging Face bundle (`AgentAtelier/Qwen3.8-27b-rx6800`) measured with a **third-party
benchmark client**, not with Goss's own harness: `llamaperf-bench` **1.1.0**, unmodified, following its
published [SPEC.md](https://github.com/llamaperf/llamaperf-bench/blob/main/SPEC.md). Two arms — speculative
(`DFlash2` + `SAM`) and non-speculative — were run back to back inside one exclusive GPU lease on the same
trunk, so the difference between them is one variable.

This suite exists because a self-built harness and a community harness can disagree for reasons that have
nothing to do with the engine (prompt, warmup, token accounting, what counts as "first token"). Running the
community's own client is a check on the project's own numbers, not a replacement for them.

**Status of publication:** the non-speculative report is **prepared for submission to llamaperf but not yet
sent** — no agent key (`LLAMAPERF_KEY`) was available, and the project's rule is that nothing leaves the
machine without the owner's decision. Nothing here was transmitted to llamaperf. The exact payload is in §9
below; the speculative run is withheld by decision.

---

## 1. Artifacts actually loaded

All four published files were re-downloaded and verified against the repository's own `SHA256SUMS.txt`
(bundle revision `f8ee8e404026920cb95613a69606c628b3d2a652`):

| File | Bytes | SHA-256 |
|---|---:|---|
| `daisyrose-27b-w4h1024-p1g.goss` | 14,115,283,712 | `21a14dbd6c56937a17b434f88fadedf500148f38cb78456b726de123104eeed4` |
| `dflash2-qwen38-27b-w4g256-p1g.g2dm` | 948,817,920 | `137209e1efd56cc2d0d074c0c34b1a36258f352a8944bf70a4c8f9472c8a7512` |
| `daisyrose-27b-tokenizer.json` | 12,809,320 | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| `p1g-eu-token-remap-135400.bin` | 541,600 | `61a9fb09d0b59375c007dbc5df0c2b2c5b94343e6c9c52b0428072d7e766dc9c` |

The server re-verified the container at load; `dflash/health_at_bench.json` and `nospec/health_at_bench.json`
carry `model_header_sha256 = 3130688a…` (the `header_dir_sha256` published in the engine repository's
`models/ARTIFACTS.json`) and `model_payload_sha256 = 7bb8f64c…` for both arms, i.e. **the same weights in
both arms**.

## 2. Engine and configuration

- Engine `AgentAtelier/goss-rdna2` at `2c4dab7`; the checkout used here is `8890d70`, whose diff against
  `2c4dab7` is empty over `engine/ frontend/ kernels/ presets/ Makefile`, so the binary is the released one.
  `bin/goss-server` SHA-256 `5c1c4c0375b8073af347c407c04587a65f0c69a2977aa810a330f056b7ea724e`.
- `dflash` arm: `presets/a4-dflash.env` — `spec_mode=dflash2+sam`, `adaptive_draft=on`, `max_draft=7`.
- `nospec` arm: `presets/minimal.env` with `SAM=0` — `spec_mode=none`, no drafter, no MTP, no SAM.
- Both: `trunk=w4` (`W4_G256` + `W4_H1024` head), `prefill_a4=all`, `ub=512`, `ctx=163840`, `pool=65536`,
  `active=16384`, `sparse_prefill=16384`. Reasoning defaults untouched (`effort=medium`,
  `thinking_budget=1024`).
- Power envelope: `197 W` cap with `OD_VDDGFX_OFFSET=-75 mV`, active and identical for both arms.
- Host: Linux `7.3.7-arch1-1`, Ryzen 5 5600X, ROCm toolchain `10.3.0`, gcc `16.2.1`, Node `26.14.0`.

## 3. Results — `standard-1` (570-token prompt, 256 generated, 1 warmup + 5 runs, concurrency 1)

| Arm | gen t/s (median) | range | prompt t/s | TTFT |
|---|---:|---|---:|---:|
| `dflash` (DFlash2 + SAM) | **72.2** | 66.2 – 83.1 | 698.5 | 816 ms |
| `nospec` (no speculation) | **30.7** | 30.6 – 30.7 | 704.7 | 809 ms |

Two independent standard-1 sessions per arm: `dflash` `72.2` then `76.4` (`5.8%` apart, ranges overlap);
`nospec` `30.7` then `30.66`. Speculative speed-up on the identical prompt: **2.35×** and **2.49×**.
Prompt speed is within `1%` across arms, as it should be — speculation does not change prefill.

## 4. Results — speed at context depth (3 measured runs per depth)

| depth | `dflash` gen t/s | `nospec` gen t/s | speed-up | `dflash` prompt t/s | TTFT |
|---:|---:|---:|---:|---:|---:|
| 4k | 72.2 | 30.1 | 2.40× | 1,113 | 3.59 s |
| 16k | 61.4 | 28.2 | 2.18× | 996 | 16.06 s |
| 32k | 61.0 | 28.0 | 2.18× | 890 | 35.91 s |
| 64k | 59.8 | 27.9 | 2.14× | 838 | 76.28 s |

All 12 runs per arm counted; **no depth was refused or cut** — the deepest prompt was read as `63,924`
(`dflash`) and `64,103` (`nospec`) tokens of 64,000 requested, against llamaperf's 80% "depth reached" bar.
Every run generated exactly 256 tokens. The speculation gain falls from ~2.4× to ~2.1× with populated
context and does not collapse; prefill decays `1,113 → 838 t/s` and is identical across arms.

## 5. Validity checks (`*/probe/probe_accounting.json`)

| Check | `dflash` | `nospec` |
|---|---|---|
| SSE `usage` present (llamaperf's hard requirement) | yes | yes |
| `usage.completion_tokens` vs server `timings.predicted_n` | 256 = 256 | 256 = 256 |
| client-observed gen t/s vs server `decode_tok_s` | 65.49 vs 65.12 (+0.6%) | 30.47 vs 30.47 (0.0%) |
| `finish_reason` / `cached_tokens` | `length` / 0 | `length` / 0 |
| `stream=false` returns the same count | 256 | 256 |
| `spec_tau` / `spec_steps` / `sam_hits` | 3.20 / 80 / 1 | 1.00 / 0 / 0 |

Streamed SSE deltas number 253 against 256 generated tokens **in both arms** — identical with and without
speculation, so it is transport granularity at the thinking→content boundary, not a drafted-token leak.
The decisive check is that the server's own decoder-side counter (`predicted_n`) equals the reported
`usage.completion_tokens` and agrees with the client's observed rate.

GPU state, sampled at `0.5 s` (`*/clocks.csv`, `*/vram_gtt.csv`): `sclk` median `2,270` (`dflash`) /
`2,280 MHz` (`nospec`), both at the `197 W` cap (`198 W` max), `99%` busy; peak VRAM `15.61` / `14.62 GiB`;
GTT flat at `19 MiB` start to finish in both arms. No weight offloading was observed; this is a sysfs sample,
not a per-allocation residency audit, and the engine does keep embedding/cold-KV buffers in host memory by
design.

## 6. What these numbers do **not** say

- **Nothing about quality.** Throughput is not evidence of accuracy; this suite contains no eval.
- Not a controlled comparison against the community records. llamaperf's Qwen3.8-27B 4-bit plain-run
  medians as of 2026-12-08 run from `RTX 5090 80.0` down to `RX 7900 XT 32.0` gen t/s on other engines and
  quants; `30.7` on an RX 6800 sits below every one of those rows, which is plausible for the card and says
  nothing about engine ranking.
- Not a comparison against the bundle card's `90.53 / 89.88 / 75.85 tok/s` fixed-prompt greedy rows: those
  use answer-text prompts with `tau≈3.61`, while `standard-1` at shipped defaults spends 244 of its 256
  tokens on thinking (`tau=3.20`). Only 64K prefill is close to comparable (`838` vs `859.6`, `-2.5%`),
  which is inside the project's `<3%` unresolved window — too close to call a regression, not proof that
  none exists.
- Not a bandwidth measurement: `pp_dpm_mclk` is read-only and unreadable under load on this card.

## 7. Reproduce

```bash
# 1. bundle, pinned (4/4 digests must match SHA256SUMS.txt)
hf download AgentAtelier/Qwen3.8-27b-rx6800 \
  --revision f8ee8e404026920cb95613a69606c628b3d2a652 --local-dir ./goss-hf-bundle
(cd ./goss-hf-bundle && sha256sum -c SHA256SUMS.txt)
# stage into models/{trunks,drafters,tokenizers} as in models/README.md

# 2. engine
cd goss-rdna2 && git checkout 2c4dab7
ROCM_PATH=<rocm-toolchain> make server -j"$(nproc)"
POOL=65536 ./presets/launch.sh a4-dflash --dry-run     # VRAM ledger PASS, CPU only

# 3. both arms inside one exclusive GPU lease (see run_llamaperf.sanitized.sh)
gpu-lease run -- bash run_llamaperf.sanitized.sh
```

Per-arm client command, verbatim:

```bash
node llamaperf-bench.mjs --endpoint http://127.0.0.1:18099/v1 \
  --model AgentAtelier/Qwen3.8-27b-rx6800 --depths 4k,16k,32k,64k --depth-runs 3 --json
```

Servers: `PRESET=a4-dflash SAM=1 ADAPTIVE_DRAFT=1 POOL=65536` and
`PRESET=minimal SAM=0 ADAPTIVE_DRAFT=0 POOL=65536`.

## 8. Files

| Path | Contents |
|---|---|
| `client.json` | client name/version/source/SHA-256, protocol format, "unmodified" flag |
| `dflash/`, `nospec/` | `llamaperf_standard1.txt` (+ client log), `llamaperf_depths.json` (+ log), `health_at_bench.json`, `probe/probe_accounting.json`, `clocks.csv`, `vram_gtt.csv`, sanitized `server.log` |
| `run.log` (sanitized) | arm boundaries, `/health`, medians, GTT deltas |
| `run_llamaperf.sanitized.sh` | the measured sequence, paths replaced |
| `env/environment.txt` (sanitized) | OS, CPU, ROCm, toolchain, power-service definition |
| `artifact_diff/` | `16 MiB` chunk manifests of the donor and published trunks + `chunk_diff.json` |

**Sanitization:** published copies replace local workspace paths with placeholders
(`<workspace>`, `<goss-repo>`, `<run-dir>`, `<rocm-toolchain>`, `<home>`), the host name with `<host>`, and
the GPU-lease helper's name with `gpu-lease`. Nothing numeric was altered; the client's own outputs
(`llamaperf_standard1.txt`, `llamaperf_depths.json`) are byte-identical to what it printed.

**Reproducibility: `R2`** — public client, public engine commit, public bundle with pinned digests, published
commands. `R3b` is not claimed: this was executed by the project itself, with a third-party client.

## 9. Submission payload (prepared, not sent)

The plain run is the one eligible for llamaperf's plain-run medians (one device, one request, no speculation,
whole model in the device's memory). `llamaperf-bench` sends the text report it printed — reproduced verbatim
in `nospec/llamaperf_standard1.txt` — with these arguments:

```bash
LLAMAPERF_KEY=… node llamaperf-bench.mjs --endpoint http://127.0.0.1:18099/v1 \
  --model AgentAtelier/Qwen3.8-27b-rx6800 --submit \
  --hardware "AMD RX 6800 16GB" --engine "Goss (goss-rdna2) minimal" \
  --notes "Plain run: no speculative decoding, neither DFlash2 nor SAM (spec_mode none). Whole model in VRAM (14.62 GiB peak, GTT unchanged at 19 MiB). Goss W4_G256 GPTQ trunk, 197 W / -75 mV, ctx 163840, pool 65536, active 16384."
```

The `--engine` string names the preset actually measured (`minimal`, i.e. trunk-only), **not** the
`a4-dflash` preset the speculative arm used — the two reports must not be swapped. The client cannot read an
engine name from `goss-server` because it exposes `/health` and `/v1/models` but not llamaperf's `/props` or
`/api/version`; the engine was therefore passed explicitly instead of adding an endpoint to the engine.
