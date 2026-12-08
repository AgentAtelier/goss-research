# Measurement Pitfalls — a benchmark audit trail for GPU inference

This page documents **what went wrong in our own measurements** and how we caught and fixed each trap. We preserve these failures openly because benchmark errors are among the easiest mistakes to repeat on a new GPU or engine.

---

## 1. Seven Real Traps We Hit (and Defeated)

| # | What Happened | Distortion / Symptom | Root Cause | Permanent Guard Adopted |
|---|---|---|---|---|
| 1 | **Broken kernel looked `+8.2%` faster (`gdn_fdot2`)** | `27K` prefill appeared `1.082×` faster even though the entire GDN path took less time than the apparent savings | Saturated/garbage activations lowered downstream dynamic switching power on a `215 W` TDP-capped card, letting `SCLK` boost higher | Mandatory numerical parity + `--neg-ctrl` *before* interpreting throughput |
| 2 | **Silent bit flips from `-95 mV` undervolt (`PR3`)** | Output logit hash silently flipped (`a7457b7d... != 3966154c...`) on `PR4 PV3` with **0 crashes and 0 `dmesg` errors** | Silicon voltage floor crossed on one specific kernel instruction mix (`-85 mV` passed; `-95 mV` flipped) | Never trust crash-free runs alone; verify bit-exact parity at every undervolt step (`-50 / -65 mV` margin) |
| 3 | **`warmup=2` pool-refill timing mirage (`Benchmark Audit F3`)** | Published `85.0 tok/s` (`94.07 ms`) `N=8` and `+4.95%` `N=1` bias (`6–10%` distortion across `N`) | `reset_vram_pools_for_replay()` emptied every pool slot; `warmup=2` measured empty-pool refill instead of steady state (`77.7 tok/s`) | Require steady-state warmup (`warmup >= 320` on our Goss paged-KV testbed) or full multi-turn sessions |
| 4 | **`W4` quality paired with `NL4` speed (`Dec 1 Audit`)** | `.goss` v1 headers had identical `header_dir_sha256` (`b58eabdb...`) for `W4` and `NL4`; eval binaries defaulted to `W4` while server ran `NL4` | Unlabeled trunk format in `.goss` v1 + missing `--trunk` enforcement | Added `.goss` v2 `trunk_encoding` metadata + `probe_goss_file_info` strict mismatch rejection |
| 5 | **Unlabeled KV precision, active window, and sequence dependence (`F1`, `F2`)** | Comparing `28.4 tok/s` (`1K` ctx) vs `21.8 tok/s` (`64K` ctx) looked like `24%` server overhead; `active=16K -> 8K` shifted latency `6.06 ms` | `goss2` KV was `34.0 MiB/1K` (`Q8/Q8 + Mean-Key`), not `26.0 MiB/1K`; long-context paging misses depend on sequence structure (`+9.2%` at `64K` between two sequences) | Every throughput claim must state KV format, populated length, `active_tokens`, `pool`, `N`, and sequence ID |
| 6 | **Non-monotone & misleading evaluation domains (`json_real_2k`, `needle_128k`, `code24`)** | Restoring tensors to exact `BF16` *raised* `json_real_2k` KLD (`0.2178 -> 0.2504`); `needle_128k` read `0.2275` KLD (`11.4×`); `code24` hit `24/24` ceiling once starters were fixed | Synthetic/outlier artifacts broke ranking; single-window dense PPL confounded text difficulty with length (`G3`) | Treat non-monotonicity under higher precision as an investigation trigger; use matched-tail scoring (`--match-tail`) and explicit quarantine checks (`eval_stats.py`) |
| 7 | **Stale eval binaries & silent `0.0` defaults (`Track 3 / Track Q`)** | Stale `goss_ppl_eval` made broken kernels look bit-exact; `.get("kld_mean", 0.0)` silently logged `0.000000` on missing keys | Eval binaries built outside main `Makefile` + permissive JSON parsing | Build all eval binaries in `Makefile` (`bin/goss-eval`) and hard-fail on missing JSON keys (`require_key`) |

---

## 2. Sub-3% Testbed Variance Observation

On our RX 6800 testbed with `auto` DPM clocks (`pp_dpm_mclk` unobservable under load) and thermal drift (`65 -> 94 °C`), cross-window throughput differences under `~3%` fell within run-to-run noise. This is an empirical observation from our testbed rather than a universal GPU threshold; measure your own hardware's variance floor and use **same-session alternating ABBA pairs** with `0.2 s` sysfs logging (`power_w`, `sclk_mhz`, `temp_junction_c`, `vram_used_bytes`, `gtt_used_bytes`) before claiming small wins.
