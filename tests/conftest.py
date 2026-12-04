from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import uuid

import pytest

# Phase 0: run the suite in a development auth posture so the fail-closed startup
# guard (assert_secure_auth) and the open-mode auth context resolve without real
# OIDC config. Individual tests override via monkeypatch.
os.environ.setdefault("REOS_ENV", "development")
# The network guard below refuses the Hugging Face Hub; without offline mode huggingface_hub retries
# with backoff for minutes per model load before giving up. Offline mode reads the local cache
# directly and fails fast when the model is not there. Export HF_HUB_OFFLINE=0 to override.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if os.name == "nt":
    try:
        import _pytest.pathlib as pytest_pathlib

        pytest_pathlib.cleanup_dead_symlinks = lambda _root: None
    except Exception:
        pass


_REAL_GETADDRINFO = socket.getaddrinfo
_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex


def _is_loopback(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode(errors="ignore")
    return host in (None, "", "localhost", "::1", "0.0.0.0") or (
        isinstance(host, str) and host.startswith("127.")
    )


@pytest.fixture(autouse=True)
def _no_outbound_network(request, monkeypatch):
    """Unit tests never reach the internet; loopback (Postgres/Neo4j services) stays open.

    A provider test that forgot to stub its client used to call the public
    Overpass mirrors for real; a slow mirror trickling bytes under the 15 s read
    timeout hung the whole suite (and the CI job) indefinitely. With this guard a
    forgotten stub fails fast as a connection error, which the providers already
    treat as a degraded provider. Mark a deliberate live test with
    ``@pytest.mark.network`` to opt out.
    """
    if request.node.get_closest_marker("network"):
        yield
        return

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_loopback(host):
            raise socket.gaierror(socket.EAI_NONAME, f"outbound network disabled in unit tests: {host!r}")
        return _REAL_GETADDRINFO(host, *args, **kwargs)

    def _check(address) -> None:
        if isinstance(address, tuple) and not _is_loopback(address[0]):
            raise ConnectionRefusedError(f"outbound network disabled in unit tests: {address[0]!r}")

    def guarded_connect(self, address):
        _check(address)
        return _REAL_CONNECT(self, address)

    def guarded_connect_ex(self, address):
        _check(address)
        return _REAL_CONNECT_EX(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    yield


@pytest.fixture(autouse=True)
def _restore_os_environ():
    """Snapshot ``os.environ`` and restore it after every test.

    Some production code paths write directly to ``os.environ`` rather than
    going through ``monkeypatch`` — e.g. ``pipeline_orchestrator`` sets
    ``REOS_PER_CATEGORY_QUOTAS_JSON`` / ``REOS_QUOTA_STRATEGY`` in its CLI path.
    Without restoration those leak into later tests and make env-driven
    behaviour (discovery categories, quota strategy) order-dependent — e.g. a
    leaked single-category quota drops ``transit_oriented_land`` (the only
    ``rezoning_play`` asset class) from the default land plan. Restoring the
    pre-test environment isolates every test from that class of leak.
    """
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in snapshot]:
            del os.environ[key]
        for key, value in snapshot.items():
            if os.environ.get(key) != value:
                os.environ[key] = value


@pytest.fixture
def tmp_path() -> Path:
    """Repo-local temp directory to avoid Windows ACL issues in user temp roots."""

    base_dir = Path("cache") / "pytest" / "manual-runtime"
    base_dir.mkdir(parents=True, exist_ok=True)
    path = base_dir / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
