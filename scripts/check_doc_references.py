#!/usr/bin/env python3
"""check_doc_references.py — a doc stays in this repository only while a gate can catch it lying.

Policy: alvarovaqueroserantes/docs-vault docs/10-playbooks/CODE_REPO_DOCS_POLICY.md. Business records,
plans, sign-offs and deliverables live in docs-vault; what remains under docs/ is technical
documentation whose checkable claims are verified here on every CI run:

  1. every backticked path (`src/x.py`, `config/`, `tests/test_y.py::name`, `f.py:120`) is in git;
  2. every <PREFIX>_* environment variable a doc names is read somewhere in the code (src/,
     scripts/, frontend/, config/, ops/, migrations/, docker-compose*.yml, Dockerfile*, Makefile);
  3. every relative Markdown link resolves to a tracked file or directory.

Skipped on purpose: fenced code blocks; runtime artefacts that never live in git (data/, cache/,
logs/, reports/, run-stage folders such as 03_processed/, .env files, bare `*.json` names); URL
routes; placeholders (`<run_dir>/x` passes when its parent is tracked). `{a,b}` and `{1..3}`
expand; globs must match at least one tracked file.

Usage:  python scripts/check_doc_references.py          # exit 1 on any finding
        python scripts/check_doc_references.py --list   # also print the docs in scope
No third-party dependencies.
"""
from __future__ import annotations

import fnmatch
import itertools
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

EXTRA_DOCS = ("frontend/README.md", "frontend/tests/e2e/README.md")
CODE_ROOTS = ("src/", "scripts/", "frontend/", "config/", "ops/", "migrations/")
CODE_FILES = re.compile(r"^(docker-compose[^/]*\.ya?ml|Dockerfile[^/]*|Makefile|pyproject\.toml)$")
SKIP_CODE = re.compile(r"(^|/)(node_modules|\.next|__pycache__)/")
RUNTIME_ROOTS = {
    "data", "cache", "logs", "reports", "runs", "outputs", "manifests", "backups",
    "graphify-out", ".venv", "venv", "node_modules", ".next", "tmp", "artifacts",
}
RUNTIME_SEGMENT = re.compile(r"^(\d{2}_[a-z0-9_]+|_overrides|_generated|_drafts)$")
CODE_EXT = (
    ".py", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".yaml", ".yml", ".toml", ".md", ".sh",
    ".ps1", ".sql", ".ini", ".cfg", ".css", ".ipynb",
)
# A bare artefact name (`city_manifest.json`) is something a run writes, not a file in git.
ARTEFACT_EXT = (
    ".json", ".jsonl", ".csv", ".txt", ".html", ".parquet", ".log", ".pkl", ".pt", ".npz",
    ".graphml",
)
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SUFFIX = re.compile(
    r"(::[\w\[\]\-.]+|#L?\d+(-L?\d+)?|#[\w\-]+|:L?\d+(-L?\d+)?(:\d+)?|:[A-Za-z_]\w*(\(\))?)$"
)


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def detect_prefix(files: list[str]) -> str:
    for prefix in ("WTB", "REOS"):
        needle = f'"{prefix}_ENV"'
        for f in files:
            if not (f.startswith("src/") and f.endswith(".py")):
                continue
            if needle in (ROOT / f).read_text(encoding="utf-8", errors="ignore"):
                return prefix
    raise SystemExit("cannot detect the environment-variable prefix (WTB_ or REOS_)")


def expand_braces(token: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", token)
    if not m:
        return [token]
    inner = m.group(1)
    rng = re.fullmatch(r"(\d+)\.\.(\d+)", inner)
    if rng:
        options = [str(i) for i in range(int(rng.group(1)), int(rng.group(2)) + 1)]
    else:
        options = inner.split(",")
    return list(itertools.chain.from_iterable(
        expand_braces(token[: m.start()] + o.strip() + token[m.end():]) for o in options
    ))


def main() -> int:
    files = tracked_files()
    tracked = set(files)
    dirs: set[str] = set()
    for f in files:
        d = posixpath.dirname(f)
        while d and d not in dirs:
            dirs.add(d)
            d = posixpath.dirname(d)
    basenames = {posixpath.basename(f) for f in files}
    top_level = {f.split("/", 1)[0] for f in files if "/" in f}

    prefix = detect_prefix(files)
    # `WTB_X*` is a wildcard and `WTB_SITESCOUT.md` a file name: neither is a variable to look up.
    env_re = re.compile(rf"\b{prefix}_[A-Z0-9_]*[A-Z0-9]\b(?![*]|\.[A-Za-z])")
    known_env: set[str] = set()
    for f in files:
        if (f.startswith(CODE_ROOTS) or CODE_FILES.match(f)) and not SKIP_CODE.search(f):
            source = (ROOT / f).read_text(encoding="utf-8", errors="ignore")
            known_env.update(env_re.findall(source))

    docs = [f for f in files if (f.startswith("docs/") and f.endswith(".md")) or f in EXTRA_DOCS]
    if "--list" in sys.argv:
        print("\n".join(docs))

    def exists(rel: str, anchored: bool) -> bool:
        """`anchored`: the path starts at the repo root or the doc. Otherwise it may be written
        relative to a package the text names (`graph/workflow.py` under src/agentic_layer/)."""
        rel = rel.rstrip("/")
        if any(ch in rel for ch in "*?["):
            return any(fnmatch.fnmatch(f, rel if anchored else f"*{rel}") for f in files)
        if rel in tracked or rel in dirs or f"{rel}.py" in tracked:
            return True
        if "/" not in rel:
            return rel in basenames
        if anchored:
            return False
        return any(f.endswith("/" + rel) for f in files) or any(d.endswith("/" + rel) for d in dirs)

    def check_path(doc: str, raw: str) -> bool | None:
        """False for a path that does not exist; None when the token is not a checkable path."""
        token = raw.strip().strip("'\"()[],;").rstrip(".:")
        if not token or "..." in token:
            return None
        if token.startswith(("http://", "https://", "mailto:", "$", "~", "-", "@")):
            return None
        token = SUFFIX.sub("", token)
        if not token or "](" in token or re.search(r"[=|]", token) or re.fullmatch(r"\.\w+", token):
            return None
        root_relative = token.startswith("/")
        if root_relative:
            # `/CLAUDE.md` or `/src/x.py` is a repo path; `/api/v1/runs` is a URL route.
            stripped = token.lstrip("/")
            head = stripped.split("/", 1)[0]
            if not (head in top_level or ("/" not in stripped and stripped.endswith(CODE_EXT))):
                return None
            token = stripped
        doc_relative = token.startswith(("./", "../"))
        anchored = root_relative or doc_relative or (
            "/" in token and token.split("/", 1)[0] in top_level
        )
        if "/" not in token:
            if token.endswith(ARTEFACT_EXT) or not token.endswith(CODE_EXT):
                return None
        elif not anchored and not token.endswith(CODE_EXT):
            return None
        segments = [s for s in token.split("/") if s not in ("", ".", "..")]
        if not segments or segments[0] in RUNTIME_ROOTS:
            return None
        if segments[0].startswith(".env") and token != ".env.example":
            return None
        if any(RUNTIME_SEGMENT.match(s) for s in segments):
            return None
        if "<" in token or "path/to" in token:
            parent = token.split("<", 1)[0].split("path/to", 1)[0].rstrip("/")
            return None if not parent or exists(parent, anchored) else False
        for candidate in expand_braces(token):
            if doc_relative:
                rel = posixpath.normpath(posixpath.join(posixpath.dirname(doc), candidate))
            else:
                rel = candidate
            if not exists(rel, anchored):
                return False
        return True

    findings: list[str] = []
    for doc in docs:
        fence = None
        text = (ROOT / doc).read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            fm = FENCE.match(line)
            if fence:
                if fm and fm.group(1)[0] == fence[0] and len(fm.group(1)) >= len(fence):
                    fence = None
                continue
            if fm:
                fence = fm.group(1)
                continue
            for span in CODE_SPAN.finditer(line):
                for part in span.group(2).split():
                    if check_path(doc, part) is False:
                        findings.append(f"{doc}:{lineno}: path not in git: `{part}`")
            for var in sorted(set(env_re.findall(line)) - known_env):
                findings.append(f"{doc}:{lineno}: env var not read anywhere in the code: {var}")
            for target in LINK.findall(CODE_SPAN.sub("", line)):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = unquote(target.split("#", 1)[0])
                if path_part:
                    rel = posixpath.normpath(posixpath.join(posixpath.dirname(doc), path_part))
                    if rel not in tracked and rel not in dirs:
                        findings.append(f"{doc}:{lineno}: broken link -> {target}")

    for finding in findings:
        print(f"ERROR {finding}")
    print(f"\n{len(docs)} docs checked ({prefix}_* variables); {len(findings)} finding(s).")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
