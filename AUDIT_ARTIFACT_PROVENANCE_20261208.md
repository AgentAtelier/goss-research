# Audit — which artifact is behind each published result (`2026-12-08`)

**Trigger.** While preparing an independent benchmark of the published bundle, the local pack that most
in-workspace experiments had been using (`daisyrose-27b-v0-w4head-h1024.goss`) turned out **not** to be the
pack published on Hugging Face (`daisyrose-27b-w4h1024-p1g.goss`): same byte size, same dimensions,
different SHA-256. That raised an obvious question — which published numbers were measured on which file?

**Scope.** Documentation and byte-level artifact comparison only. No evaluation was re-run, no pack was
rebuilt, repacked or modified, and nothing was downloaded beyond the published bundle itself (already
verified in [`data/llamaperf_20261208/`](data/llamaperf_20261208/)).

---

## 1. The three 27B packs in play

| ID | File | Container | Quantization | SHA-256 | Role |
|---|---|---|---|---|---|
| **A — donor** | `daisyrose-27b-v0-w4head-h1024.goss` | `.goss` **v1** | RTN `W4_G256` + `W4_H1024` head | `d41794aa…bad369` | the pack most in-workspace `goss2` experiments loaded |
| **B — published** | `daisyrose-27b-w4h1024-p1g.goss` | `.goss` **v2** | GPTQ `W4_G256` (`v0.5` trunk) + `W4_H1024` head | `21a14dbd…eeeed4` | the Hugging Face bundle, revision `f8ee8e40…` |
| **C — oracle** | `daisyrose-27b-rx6800.goss` | `.goss` v1 | `W4_G256` + `W8_ROW` head | `fec09e2c…ced9a0` | dense reference for 64K matched-tail KLD |

## 2. What the byte comparison shows

`cmp` reports the first difference at **byte 5**, the container format version (`1` vs `2`); the remaining
header fields at offsets `5–63` are identical, including `n_layers=64`, `vocab=135,400` and the same
`d_model`/`d_ff`. Both files are exactly `14,115,283,712` bytes.

A `16 MiB` chunk manifest of both files (`data/llamaperf_20261208/artifact_diff/`) shows **720 of 842 chunks
differ**, beginning at chunk 0 and continuing to the end of the file. Only 122 chunks match, which is
consistent with zero-filled padding rather than with shared tensors.

**Conclusion: A and B are not the same weights in a different wrapper.** The residual difference is not a
container detail; the quantized payload itself differs across essentially the whole model. That is exactly
what the KLD record says independently: `0.147790` for the RTN pack versus `0.082524` for the GPTQ pack — a
`-44.2%` change in quantization error, which cannot come from a header field.

## 3. Claim → artifact map

### Measured on **B**, the published trunk

| Claim | Evidence pinning it to B |
|---|---|
| 2K 3-domain KLD `0.082524`, 64K matched-tail KLD `0.026774`, HellaSwag `348/500 = 69.60%`, HTTP `90.53 / 89.88 / 75.85 tok/s`, 64K prefill `859.6 tok/s` | `data/certification_20261207/followup_pack_ab/goss_eval/a4_dflash_v05_w4h1024.json` → `conditions.model_path`; `data/certification_20261207/win1/a4_dflash_a16k.json` → `conditions.model_path = models/trunks/daisyrose-27b-w4h1024-p1g.goss`; `win2/a4-dflash_results.json` → `model`; `win3/a4-dflash/health.json` → `model` |
| needles `10/10`, 7-preset HTTP contract & parity | win1–win4 of the same certification suite |
| llamaperf plain `30.7 tok/s` / DFlash2 `72.2 tok/s` | `data/llamaperf_20261208/*/health_at_bench.json` (`model_payload_sha256 = 7bb8f64c…`) |

### Measured on **A**, the RTN donor

| Claim | Evidence |
|---|---|
| HumanEval `161/164 = 98.17%` (both the Dec-6 `983.54 s` run and the Dec-4 `1,137.76 s` baseline) | the `a4-dflash` preset's default model path is `goss/models/daisyrose-27b-v0-w4head-h1024.goss`; the bundle card and `docs/BENCHMARKS.md` both label the HumanEval rows *"earlier RTN 4-bit pack / not rerun on the GPTQ pack"* |
| RTN 2K KLD `0.147790` (and therefore the `-44.2%` splice claim's baseline) | `docs/BENCHMARKS.md` "`a4-dflash` *(earlier RTN pack)*"; `docs/ROADMAP.md` "`a4-dflash 0.1478` on `v0`" |
| IFBench `28/30`, GPQA `22/30` paired slices; HellaSwag `347/500 = 69.40%` baseline | `docs/BENCHMARKS.md` sections labelled RTN pack; `followup_pack_ab/hellaswag/compare_v0_vs_v05_w8head.json` (`arm_a = a4-dflash`) |
| `goss2` serving/decoding memory studies: `a4_cert_20261204`, `decode_mem_20261206` (`d1`/`d2`/`d3`/`d5`), `d2_topk_sdma`, `d3_active_kv`, `d6_sdma`, `pr1_runtime`, `prefill_het`, `adapt_server_cert`, `d1c_tier2_tree` (`a4_paged` arm), `climb_20261205` | each report names `daisyrose-27b-v0-w4head-h1024.goss` in its conditions block |

### Provenance hazards worth knowing about

- **A `-p1g`-named file that is actually the donor.** `goss2/results/daisy_vnext_r1/daisyrose-27b-vnext-w4h1024-p1g.goss`
  is a **symlink to A**. Any report citing that path by name — `daisy_vnext_r1/LOCAL_EVAL_REPORT.md`,
  `climb_20261205/REPORT.md` — describes donor measurements, not the published trunk, despite the filename.
  This is the single most misleading string in the workspace history.
- **A second published-looking filename.** `followup_pack_ab` cites
  `models/trunks/daisyrose-27b-v05-w4h1024-p1g.goss` (note `v05`), which is not the name shipped on Hugging
  Face. `experiments.jsonl` asserts `artifact_sha256 = 21a14dbd…` for that experiment, which is B's digest,
  but the file itself no longer exists to re-verify.
- **Two different "vnext" packs.** The `goss2` `vnext` (Round-1, donor-based via the symlink) and the release
  `vnext` (GPTQ `v0.5` + MLA sidecar, KLD `0.1434`) share a name and are different artifacts.

## 4. Which public claims needed qualification

| Location | Issue | Status |
|---|---|---|
| `goss-rdna2` `docs/ROADMAP.md` (branch-6 summary line) | listed "`a4-dflash` HumanEval `161/164` (`98.17%`)" among certified release-preset results **without** a pack qualifier, next to KLD rows that *are* labelled "on `v0`" | **qualified** in this pass — adds "(RTN pack; HumanEval not rerun on the GPTQ pack)" |
| `goss-rdna2` `docs/BRANCH6_EVAL_AND_CERTIFICATION.md` (§ HumanEval result) | the HumanEval result sat inside the release-certification document with no pack statement in the section | **qualified** in this pass — section now states the pack and that it predates the GPTQ trunk |
| `goss-rdna2` `README.md`, `docs/BENCHMARKS.md` | HumanEval row already labelled *"earlier RTN 4-bit pack … not rerun on the GPTQ pack"*; KLD row already labelled *"earlier RTN pack"* | already correct — no change |
| `goss-research` `FINDINGS.md` | already separates the GPTQ row from "Separately, on the earlier RTN 4-bit pack, …" | already correct — no change |
| Hugging Face bundle card | HumanEval note already says *"measured on the earlier RTN 4-bit `a4-dflash` pack and has not been rerun on this GPTQ pack"* | already correct — no change |
| `goss2/results/*/REPORT.md` (in-workspace) | most name the donor path explicitly, which is sufficient for a reader who has it; the `-p1g` symlink case is not self-evident | internal only, not published; flagged here |

**No public number was found to be attached to the wrong artifact.** The failure mode discovered here is not
a swapped number — it is a **naming** confusion (`-p1g` in a filename and a `v0-w4head` file with the same
byte size) plus one unqualified summary line. Both are now corrected or documented.

## 5. What remains uncertain

1. **Is `daisyrose-27b-v05-w4h1024-p1g.goss` byte-identical to the shipped `daisyrose-27b-w4h1024-p1g.goss`?**
   The index says yes (same digest), the file is gone, and the names differ. Until someone rebuilds or finds
   it, treat the `followup_pack_ab` rows as B **by index assertion**, not by re-hashed file.
2. **Which pack produced `BRANCH6`'s HumanEval throughput rows** (`137.53 tok/s`, `tau 5.647`) — the doc never
   recorded a path; the "RTN pack" label comes from the bundle card and `BENCHMARKS.md`, i.e. from later
   documentation rather than from the run's own record.
3. **`data/historical_v1/fusion_lmhead_results.json`** references a `w4h1024` pack without a digest; it
   predates the p1g naming, so it is most likely the donor, but that is inference, not a recorded pin.
4. **Why the two payloads differ is inferred, not decoded.** The RTN-vs-GPTQ explanation is consistent with
   the KLD gap and the file sizes, but this audit did not decode per-tensor tables to prove layer-by-layer
   correspondence. A tensor-level diff would settle it and is the natural next step if any number ever needs
   to move between the two packs.
5. **No engine-behaviour claim is made here.** Whether the same code path produces identical *quality* on
   both packs is already answered empirically by the KLD numbers (`0.147790` vs `0.082524`); it is not
   answered for throughput, because no A/B throughput pair with a pinned digest exists.

## 6. Method (repeatable, CPU-only)

```bash
# first difference, then the container version at that offset
cmp -b donor.goss published.goss     # -> differ: byte 5: 1 ^A  2 ^B
od -A d -c -N 64 donor.goss          # G O S S 001 ...
od -A d -c -N 64 published.goss      # G O S S 002 ...  (identical through offset 63)

# 16 MiB chunk manifests; manifests ship in artifact_diff/, generated by
#   python3 - <<'EOF'
#   import hashlib
#   for p in ("donor.goss", "published.goss"):
#       with open(p, "rb") as fh:
#           print([hashlib.sha256(fh.read(16 << 20)).hexdigest() for _ in iter(int, 1)])
#   EOF
# (loop until read() returns b""; the exact routine is publish_to_research.py in the
#  measurement directory of the engine workspace)
```

Published outputs: [`data/llamaperf_20261208/artifact_diff/chunk_diff.json`](data/llamaperf_20261208/artifact_diff/chunk_diff.json)
plus the two manifests beside it. `cmp -l` was deliberately **not** used: on 14 GB of differing payload it
would emit hundreds of gigabytes of text.

## 7. Standing rule this audit adds

> A number about the 27B pack must travel with the **trunk digest**, not the file name. `-p1g` appears in a
> symlink that points at the non-p1g donor, and the donor and the published trunk have the same byte size, so
> neither the name nor `ls -l` can distinguish them. `/health` now reports `model_header_sha256` and
> `model_payload_sha256`; cite those.
