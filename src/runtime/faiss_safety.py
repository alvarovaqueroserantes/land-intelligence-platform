"""Gate for FAISS pickle deserialization (Phase 2 — D-033).

LangChain's ``FAISS.load_local(..., allow_dangerous_deserialization=True)``
unpickles the docstore — code execution if the index directory is attacker-
writable (shared volume, multi-tenant host, poisoned cache). This gate only
permits the dangerous load from a trusted local path (the repo's cache/data
roots) unless an operator explicitly opts in/out via ``REOS_FAISS_ALLOW_PICKLE``.
"""
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_trusted_roots() -> list[Path]:
    return [(_REPO_ROOT / "cache").resolve(), (_REPO_ROOT / "data").resolve()]


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def faiss_pickle_allowed(index_dir: object, *, trusted_roots: list[Path] | None = None) -> bool:
    """Whether pickle deserialization of the FAISS index at `index_dir` is allowed.

    ``REOS_FAISS_ALLOW_PICKLE``: "1"/"always" → always; "0"/"never" → never;
    default "auto" → only when `index_dir` resolves under a trusted local root.
    """
    mode = os.getenv("REOS_FAISS_ALLOW_PICKLE", "auto").strip().lower()
    if mode in {"1", "true", "yes", "always"}:
        return True
    if mode in {"0", "false", "no", "never"}:
        return False
    roots = trusted_roots if trusted_roots is not None else _default_trusted_roots()
    try:
        resolved = Path(str(index_dir)).resolve()
    except Exception:
        return False
    return any(_is_within(resolved, root) for root in roots)
