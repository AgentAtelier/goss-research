#!/usr/bin/env python3
"""Privacy, anonymization, link, and experiment-index audit for goss-research."""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = {
    "private_path": re.compile(r"/home/mrg|/mnt/backup|/Users/", re.I),
    "personal_project": re.compile(r"schmelz|yolanda|grengewald|eislek|larochette|remich|godot|gpu-handoff|stage4_medium", re.I),
    "email_proton": re.compile(r"proton\.com", re.I),
    "goss4": re.compile(r"\bgoss4\b", re.I),
    "lux_names": re.compile(r"\b(?:fuedem|stroum|fassong|mooss|letzebuerg|lëtzebuerg)\b", re.I),
    "secrets": re.compile(r"\bghp_[A-Za-z0-9]{20,}\b|\bhf_[A-Za-z0-9]{20,}\b|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
}

MANGO_RE = re.compile(r"\bmango\b", re.I)
QWEN4_RE = re.compile(r"qwen4", re.I)

ALLOW_QWEN4_FILES = {
    "data/corpora/corpus_ext_131k_ids.csv",
    "data/corpora/needle_27k_clean_ids.csv",
    "data/corpora/needle_64k_clean_ids.csv",
    "data/corpora/needle_128k_clean_ids.csv",
}
ALLOW_MANGO_FILES = {
    "data/certification_20261207/win4/a4_humaneval/responses.jsonl",
}
SELF_ALLOWLIST = {
    "tools/audit_research_repo.py",
}

LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def _load_decoder(tok_json: Optional[Path], remap_bin: Optional[Path]):
    if tok_json is None or remap_bin is None or not tok_json.is_file() or not remap_bin.is_file():
        return None
    tok = json.loads(tok_json.read_text(encoding="utf-8"))
    raw = remap_bin.read_bytes()
    n_vocab = len(raw) // 4
    remap = struct.unpack(f"<{n_vocab}I", raw)
    id_to_tok: Dict[int, str] = {v: k for k, v in tok["model"]["vocab"].items()}
    for at in tok.get("added_tokens", []):
        id_to_tok[int(at["id"])] = at["content"]

    def decode_ids(ids) -> str:
        txt = "".join(id_to_tok.get(remap[tid], "") if 0 <= tid < n_vocab else "" for tid in ids)
        return txt.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")

    return decode_ids


def scan_text(rel: str, txt: str, errors: List[str]) -> None:
    if rel in SELF_ALLOWLIST:
        return
    for name, pat in FORBIDDEN_PATTERNS.items():
        m = pat.search(txt)
        if m:
            errors.append(f"Forbidden {name} ({m.group(0)!r}) in {rel}")
    if MANGO_RE.search(txt):
        if rel in ALLOW_MANGO_FILES:
            for line in txt.splitlines():
                if MANGO_RE.search(line) and "HumanEval/67" not in line and "fruit_distribution" not in line:
                    errors.append(f"Unexpected mango mention in {rel}")
        else:
            errors.append(f"Forbidden mango mention in {rel}")
    if QWEN4_RE.search(txt) and rel not in ALLOW_QWEN4_FILES:
        errors.append(f"Forbidden qwen4 mention in {rel}")


def check_links(errors: List[str]) -> int:
    md_files = sorted(p for p in REPO_ROOT.rglob("*.md") if ".git" not in p.parts)
    for md in md_files:
        rel_md = md.relative_to(REPO_ROOT).as_posix()
        cleaned = INLINE_CODE_RE.sub("", FENCE_RE.sub("", md.read_text(encoding="utf-8")))
        for m in LINK_RE.finditer(cleaned):
            raw = (m.group(1) or m.group(2) or "").strip()
            if not raw:
                continue
            target = raw.split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md.parent / target_path).resolve()
            try:
                resolved.relative_to(REPO_ROOT.resolve())
            except ValueError:
                errors.append(f"Markdown link escapes root in {rel_md}: {raw}")
                continue
            if not resolved.exists():
                errors.append(f"Broken markdown link in {rel_md}: {raw}")
    return len(md_files)


def check_experiments_jsonl(errors: List[str]) -> int:
    path = REPO_ROOT / "experiments.jsonl"
    if not path.is_file():
        errors.append("Missing experiments.jsonl")
        return 0
    count = 0
    seen_ids: Set[str] = set()
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        count += 1
        eid = rec["experiment_id"]
        if eid in seen_ids:
            errors.append(f"Duplicate experiment_id {eid!r} on line {idx}")
        seen_ids.add(eid)
        for key in ("report", "raw_data"):
            rel = rec.get(key)
            if rel and not (REPO_ROOT / rel).exists():
                errors.append(f"Missing {key} path {rel!r} for {eid}")
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit goss-research for leaks, links, and index consistency")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer.json to decode binary/CSV token files")
    ap.add_argument("--remap", type=Path, default=None, help="Optional p1g-eu-token-remap-135400.bin")
    args = ap.parse_args()

    decode_ids = _load_decoder(args.tokenizer, args.remap)
    errors: List[str] = []
    scanned = 0
    decoded_corpora = 0

    for p in sorted(REPO_ROOT.rglob("*")):
        if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        scanned += 1
        if p.suffix == ".bin":
            if decode_ids is not None:
                raw = p.read_bytes()
                ids = struct.unpack(f"<{len(raw) // 4}i", raw)
                scan_text(rel, decode_ids(ids), errors)
                decoded_corpora += 1
            continue
        if rel.endswith("_ids.csv") and decode_ids is not None:
            raw_txt = p.read_text(encoding="utf-8").strip()
            ids = [int(x) for x in raw_txt.replace("\n", ",").split(",") if x.strip()]
            scan_text(rel, decode_ids(ids), errors)
            decoded_corpora += 1
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scan_text(rel, txt, errors)

    n_md = check_links(errors)
    n_exp = check_experiments_jsonl(errors)

    if errors:
        for e in errors:
            print(f"[RESEARCH AUDIT FAIL] {e}")
        return 1

    print(
        f"[RESEARCH AUDIT PASS] files={scanned}, decoded_corpora={decoded_corpora}, "
        f"md_docs={n_md}, experiments={n_exp}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
