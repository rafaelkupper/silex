#!/usr/bin/env python3
"""Portable Qwen4 tokenizer loader for Silex.

Supports:
  1. Standard Hugging Face `tokenizer.json` via `tokenizers` (`pip install tokenizers`)
     — pass either a path to `tokenizer.json` or a directory containing it.
  2. Optional Strata-extracted tokenizer directory (`vocab.json`, `merges.txt`,
     `token_type.json`, `tokenizer.json`) when `STRATA_TERMINAL_DIR` is set.
"""
import inspect
import json
import os
import sys
from pathlib import Path


class _HfTokenizerAdapter:
    """Thin wrapper normalizing Hugging Face `tokenizers.Tokenizer` to `.encode(str) -> list[int]` & `.decode(list[int]) -> str`."""

    def __init__(self, tok):
        self._tok = tok

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)


def load_qwen4_tokenizer(tok_path: str):
    """Return `(tokenizer, vocab_map)` from a Hugging Face `tokenizer.json` or tokenizer directory."""
    p = Path(tok_path)
    if p.is_file():
        hf_json = p
        tok_dir = p.parent
    else:
        tok_dir = p
        hf_json = tok_dir / "tokenizer.json"

    # 1. Preferred path: standard Hugging Face `tokenizers` library
    if hf_json.is_file():
        try:
            data = json.loads(hf_json.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if "model" in data and "vocab" in data.get("model", {}):
            try:
                from tokenizers import Tokenizer as HfTokenizer
            except ImportError as e:
                raise RuntimeError(
                    f"Found Hugging Face tokenizer at {hf_json}, but the `tokenizers` package is not installed. "
                    "Install it with: pip install tokenizers"
                ) from e
            hf_tok = HfTokenizer.from_file(str(hf_json))
            vmap = dict(hf_tok.get_vocab())
            return _HfTokenizerAdapter(hf_tok), vmap

    # 2. Fallback: Strata-extracted tokenizer dir (`vocab.json` + `merges.txt` + `token_type.json`)
    strata_term = os.environ.get("STRATA_TERMINAL_DIR", "")
    if strata_term and os.path.isdir(strata_term) and strata_term not in sys.path:
        sys.path.insert(0, strata_term)
    try:
        from tools import strata_tokenizer as ST  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            f"Could not load tokenizer from {tok_path}. Provide a standard Hugging Face `tokenizer.json` "
            "(with `pip install tokenizers`), or set STRATA_TERMINAL_DIR for a Strata-extracted tokenizer directory."
        ) from e

    tcfg = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vmap = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [""] * (max(vmap.values()) + 1)
    for k, v in vmap.items():
        tokens[v] = k
    merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
    types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    kwargs = {}
    if "normalizer" in inspect.signature(ST.Tokenizer.__init__).parameters:
        kwargs["normalizer"] = tcfg.get("normalizer")
    tok = ST.Tokenizer(
        tokens, merges, types, tcfg.get("pre") or "qwen35",
        tcfg.get("special_ids") or None, **kwargs,
    )
    return tok, vmap
