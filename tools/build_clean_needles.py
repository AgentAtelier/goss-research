#!/usr/bin/env python3
"""Build clean-room 27K / 64K / 128K cloze passkey needle probes.

Sources strictly limited to MIT-licensed `llama.cpp` source/docs and Public Domain
Project Gutenberg Sherlock Holmes (#1661), avoiding any private workspace paths.
Zero GPU required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class P1GEuTokenizer:
    """Minimal zero-dependency BPE encoder/decoder for P1G-EU remapped vocabs."""

    def __init__(self, tokenizer_json: Path, remap_bin: Path) -> None:
        tok = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        raw = remap_bin.read_bytes()
        n_vocab = len(raw) // 4
        self.remap: List[int] = list(struct.unpack(f"<{n_vocab}I", raw))

        self.vocab: Dict[str, int] = dict(tok["model"]["vocab"])
        self.added_tokens: Dict[str, int] = {}
        for at in tok.get("added_tokens", []):
            content = at["content"]
            tid = int(at["id"])
            self.vocab[content] = tid
            self.added_tokens[content] = tid

        self.id_to_token: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.orig_to_p1g: Dict[int, int] = {o: i for i, o in enumerate(self.remap)}
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(tok["model"]["merges"]):
            pair = tuple(m.split(" ")) if isinstance(m, str) else (m[0], m[1])
            oid = self.vocab.get(pair[0] + pair[1])
            if oid is not None and oid in self.orig_to_p1g:
                self.bpe_ranks[(pair[0], pair[1])] = rank

        self._bpe_cache: Dict[str, List[str]] = {}
        try:
            import regex as re_mod  # type: ignore
            pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            self._pre_re = re_mod.compile(pat)
        except ImportError:
            pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9_]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            self._pre_re = re.compile(pat)

        if self.added_tokens:
            escaped = sorted((re.escape(k) for k in self.added_tokens), key=len, reverse=True)
            self._special_re: Optional[re.Pattern[str]] = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while len(word) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = 1 << 60
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        chunks = self._special_re.split(text) if self._special_re else [text]
        ids: List[int] = []
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.added_tokens:
                ids.append(self.orig_to_p1g[self.added_tokens[chunk]])
                continue
            for piece in self._pre_re.findall(chunk):
                if not piece:
                    continue
                bpe_in = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                for sub in self._bpe(bpe_in):
                    oid = self.vocab.get(sub)
                    if oid is not None and oid in self.orig_to_p1g:
                        ids.append(self.orig_to_p1g[oid])
                    else:
                        for ch in sub:
                            ids.append(self.orig_to_p1g[self.vocab[ch]])
        return ids

    def decode(self, p1g_ids: List[int]) -> str:
        buf = bytearray()
        out: List[str] = []
        for pid in p1g_ids:
            if not (0 <= pid < len(self.remap)):
                continue
            tok_str = self.id_to_token.get(self.remap[pid], "")
            if tok_str in self.added_tokens:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(tok_str)
            else:
                for ch in tok_str:
                    b = self.u2b.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        if buf:
                            out.append(buf.decode("utf-8", errors="replace"))
                            buf.clear()
                        out.append(ch)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def collect_clean_paragraphs(
    llama_src: Optional[Path],
    holmes_txt: Optional[Path],
    corpus_csv: Optional[Path],
    enc: P1GEuTokenizer,
    forbidden_markers: List[str],
) -> List[str]:
    paras: List[str] = []
    seen = set()

    def add_text(txt: str) -> None:
        for para in re.split(r"\n\s*\n", txt):
            para = " ".join(para.split())
            if not (80 <= len(para) <= 1000):
                continue
            if any(m in para for m in forbidden_markers):
                continue
            key = para[:120]
            if key in seen:
                continue
            seen.add(key)
            paras.append(para)

    if corpus_csv is not None and corpus_csv.is_file():
        raw_ids = [int(x) for x in corpus_csv.read_text(encoding="utf-8").replace("\n", ",").split(",") if x.strip()]
        for i in range(0, len(raw_ids), 192):
            chunk_txt = enc.decode(raw_ids[i : i + 192])
            chunk_txt = " ".join(chunk_txt.split())
            if len(chunk_txt) < 80:
                continue
            if any(m in chunk_txt for m in forbidden_markers):
                continue
            key = chunk_txt[:120]
            if key not in seen:
                seen.add(key)
                paras.append(chunk_txt)

    if holmes_txt is not None and holmes_txt.is_file():
        add_text(holmes_txt.read_text(encoding="utf-8", errors="replace"))
    if llama_src is not None and llama_src.is_dir():
        files: List[Path] = []
        for sub in ("docs", "src", "tools"):
            base = llama_src / sub
            if base.is_dir():
                for ext in ("*.md", "*.cpp", "*.h", "*.py"):
                    files.extend(sorted(base.rglob(ext)))
        for p in files:
            try:
                add_text(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    if len(paras) < 50:
        raise RuntimeError(f"Insufficient clean paragraphs collected: {len(paras)}")
    return paras


def build_probe(
    enc: P1GEuTokenizer,
    paras: List[str],
    out_dir: Path,
    name: str,
    target_haystack: int,
    depths: List[int],
    markers: List[str],
    codes: List[str],
) -> None:
    header = (
        "<|im_start|>user\n"
        f"You will read a long technical and literary archive containing {len(markers)} secret 4-digit PASSKEY memos "
        f"(for markers {', '.join(markers)}) hidden among unrelated notes. "
        "At the end, report each exact 4-digit access code.\n\n"
        "Archive start:\n"
    )
    parts: List[str] = [header]
    cur_len = len(enc.encode(header))
    planted = [False] * len(depths)
    needle_pos: List[int] = []
    p_idx = 0

    while cur_len < target_haystack:
        if p_idx >= len(paras):
            p_idx = 0
        for i, d in enumerate(depths):
            if not planted[i] and cur_len >= int(target_haystack * d / 100.0):
                memo = f"\n[MEMO] PASSKEY for marker {markers[i]} is {codes[i]}. Remember {markers[i]} = {codes[i]}.\n"
                needle_pos.append(cur_len)
                parts.append(memo)
                cur_len += len(enc.encode(memo))
                planted[i] = True
        chunk = f"[Note #{len(parts)}] " + paras[p_idx] + "\n"
        p_idx += 1
        parts.append(chunk)
        cur_len += len(enc.encode(chunk))

    assert all(planted), f"{name}: failed to plant all needles: {planted}"

    suffix = (
        "\nArchive end.\n"
        "For reference format (unrelated examples):\n"
        "Example memo: PASSKEY for marker ZULU is 8102.\n"
        "Example memo: PASSKEY for marker YANKEE is 4471.\n"
        f"Now list the exact 4-digit codes for ZULU, YANKEE, {', '.join(markers)} in the format `MARKER = CODE`.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n</think>\n"
        "ZULU = 8102\n"
        "YANKEE = 4471\n"
    )
    prefix_ids = enc.encode("".join(parts) + suffix)
    snap_pos = len(prefix_ids)

    full_ids = list(prefix_ids)
    probes = []
    for i, (m, c, d) in enumerate(zip(markers, codes, depths)):
        lead = enc.encode(f"{m} = ")
        code_ids = enc.encode(c)
        assert enc.decode(code_ids) == c, f"Code {c} round-trip mismatch"
        nl = enc.encode("\n")
        full_ids.extend(lead)
        logit_pos = len(full_ids) - 1
        full_ids.extend(code_ids)
        full_ids.extend(nl)
        probes.append({
            "marker": m,
            "code": c,
            "depth_pct": d,
            "needle_tok_pos": needle_pos[i],
            "logit_pos": logit_pos,
            "expect_seq": code_ids,
        })

    csv_path = out_dir / f"{name}_ids.csv"
    csv_path.write_text(",".join(map(str, full_ids)) + "\n", encoding="utf-8")
    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    probes_path = out_dir / f"{name}_probes.json"
    probes_path.write_text(
        json.dumps(
            {
                "name": name,
                "sources": "MIT llama.cpp (src/docs/tools) + Public Domain Project Gutenberg #1661",
                "snap_pos": snap_pos,
                "total_tokens": len(full_ids),
                "ids_csv": csv_path.name,
                "ids_sha256": csv_sha,
                "probes": probes,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[{name}] total_tokens={len(full_ids)} sha256={csv_sha[:12]}... needle_pos={needle_pos}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate clean-room 27K/64K/128K needle CSVs")
    ap.add_argument("--corpus-csv", type=Path, default=None, help="Clean pre-tokenized CSV (e.g. corpus_ext_131k_ids.csv)")
    ap.add_argument("--llama-src", type=Path, default=None, help="Optional path to llama.cpp checkout")
    ap.add_argument("--holmes", type=Path, default=None, help="Optional path to Project Gutenberg #1661 text")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    ap.add_argument("--remap", type=Path, required=True, help="Path to p1g-eu-token-remap-135400.bin")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = P1GEuTokenizer(args.tokenizer, args.remap)
    forbidden = [
        "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO",
        "FOXTROT", "GOLF", "HOTEL", "INDIA", "JULIET",
        "KILO", "LIMA", "MIKE",
        "ZULU", "YANKEE", "PASSKEY",
    ]
    paras = collect_clean_paragraphs(args.llama_src, args.holmes, args.corpus_csv, enc, forbidden)
    print(f"[collect] {len(paras)} clean paragraphs from llama.cpp + Gutenberg #1661")

    build_probe(
        enc, paras, args.out_dir, "needle_27k_clean", 26624,
        [10, 50, 90], ["KILO", "LIMA", "MIKE"], ["7421", "3905", "6184"],
    )
    build_probe(
        enc, paras, args.out_dir, "needle_64k_clean", 64000,
        [10, 30, 50, 70, 90], ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO"], ["3847", "9215", "6048", "7391", "5162"],
    )
    build_probe(
        enc, paras, args.out_dir, "needle_128k_clean", 126000,
        [10, 30, 50, 70, 90], ["FOXTROT", "GOLF", "HOTEL", "INDIA", "JULIET"], ["4729", "8306", "1954", "6283", "9517"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
