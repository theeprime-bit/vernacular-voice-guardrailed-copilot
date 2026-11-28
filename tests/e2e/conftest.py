"""Shared pytest fixtures for the 4-tier opaque-box E2E test suite.

Collection Safety Guarantee:
- ZERO top-level imports of `app.*` or `evals.*`.
- `app.main` is loaded lazily via `importlib.import_module("app.main")` inside fixtures ONLY,
  so `pytest --collect-only tests/e2e` always succeeds cleanly pre-implementation.
- Windows-safe `live_server` fixture uses file-backed stdout/stderr logs in `tmp_path_factory`,
  `PYTHONIOENCODING=utf-8` + `PYTHONUTF8=1`, an ephemeral free TCP port, fast-fail `proc.poll()`
  health polling, and guaranteed `terminate()`/`kill()` teardown.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any, Callable, Iterator

import httpx
import pytest

from tests.e2e.helpers import PROJECT_ROOT


def _load_fastapi_app() -> Any:
    """Lazily load `app.main:app` at fixture execution time (never at collection time)."""
    mod = importlib.import_module("app.main")
    return mod.app


def _reserve_free_port() -> int:
    """Reserve and release an ephemeral free TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_tail(path: Path, max_chars: int = 2000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the workspace root."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def _raw_client() -> Iterator[Any]:
    """Session-scoped FastAPI TestClient using lazy app import."""
    from fastapi.testclient import TestClient

    app = _load_fastapi_app()
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="function")
def client(_raw_client: Any) -> Iterator[Any]:
    """Function-scoped isolated TestClient resetting demo state on setup and teardown."""
    reset_resp = _raw_client.post("/api/reset")
    assert reset_resp.status_code == 200, (
        f"Setup POST /api/reset failed: {reset_resp.status_code} {reset_resp.text}"
    )
    try:
        yield _raw_client
    finally:
        _raw_client.post("/api/reset")


@pytest.fixture(scope="module")
def tier1_eval_report(_raw_client: Any) -> dict[str, Any]:
    """Module-scoped POST /api/eval/run report for Tier 1 read-only structural checks."""
    reset_resp = _raw_client.post("/api/reset")
    assert reset_resp.status_code == 200
    resp = _raw_client.post("/api/eval/run")
    assert resp.status_code == 200, f"POST /api/eval/run failed: {resp.status_code} {resp.text}"
    return resp.json()


_PROBE_JSON_PREFIX = "PROBE_JSON:"


@pytest.fixture(scope="session")
def run_isolated_asgi_probe() -> Callable[[dict[str, str], str, int], dict[str, Any]]:
    """Run an isolated child Python probe with custom env overrides (UTF-8 safe on Windows)."""

    def _run(env_overrides: dict[str, str], script: str, timeout: int = 30) -> dict[str, Any]:
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            **env_overrides,
        }
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        assert proc.returncode == 0, (
            f"Isolated ASGI probe exited with {proc.returncode}.\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert lines, f"Isolated ASGI probe produced empty stdout. STDERR:\n{proc.stderr[-1000:]}"
        # Prefer explicit sentinel-prefixed JSON payload so Cloud Logging stdout lines never break parsing
        prefixed = [ln[len(_PROBE_JSON_PREFIX) :].strip() for ln in lines if ln.startswith(_PROBE_JSON_PREFIX)]
        if prefixed:
            return json.loads(prefixed[-1])
        return json.loads(lines[-1])

    return _run


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """Module-scoped real uvicorn subprocess on an ephemeral free TCP port (Windows deadlock-free)."""
    port = _reserve_free_port()
    base_url = f"http://127.0.0.1:{port}"
    ws_base_url = f"ws://127.0.0.1:{port}"

    log_dir = tmp_path_factory.mktemp("uvicorn_e2e")
    stdout_path = log_dir / "uvicorn_stdout.log"
    stderr_path = log_dir / "uvicorn_stderr.log"

    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }

    stdout_fh = None
    stderr_fh = None
    proc: subprocess.Popen[Any] | None = None

    try:
        stdout_fh = stdout_path.open("w", encoding="utf-8", errors="replace")
        stderr_fh = stderr_path.open("w", encoding="utf-8", errors="replace")

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "info",
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=stdout_fh,
            stderr=stderr_fh,
        )

        deadline = time.monotonic() + 20.0
        ready = False
        last_err = ""
        with httpx.Client(timeout=2.0) as probe_client:
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    stdout_fh.flush()
                    stderr_fh.flush()
                    pytest.fail(
                        f"Live uvicorn subprocess exited prematurely with code {rc}.\n"
                        f"STDOUT tail:\n{_read_tail(stdout_path)}\n"
                        f"STDERR tail:\n{_read_tail(stderr_path)}"
                    )
                try:
                    resp = probe_client.get(f"{base_url}/api/health")
                    if resp.status_code == 200:
                        ready = True
                        break
                    last_err = f"HTTP {resp.status_code}"
                except Exception as exc:
                    last_err = repr(exc)
                time.sleep(0.15)

        if not ready:
            stdout_fh.flush()
            stderr_fh.flush()
            pytest.fail(
                f"Live uvicorn server at {base_url} did not become healthy within 20s "
                f"(last error: {last_err}).\n"
                f"STDOUT tail:\n{_read_tail(stdout_path)}\n"
                f"STDERR tail:\n{_read_tail(stderr_path)}"
            )

        yield {
            "port": port,
            "base_url": base_url,
            "ws_base_url": ws_base_url,
            "stdout_log": stdout_path,
            "stderr_log": stderr_path,
        }
    finally:
        if proc is not None and proc.poll() is None:
            if os.name == "nt":
                # Kill process tree on Windows so venvlauncher.exe grandchild python.exe
                # releases log file handles cleanly before tmp_path cleanup.
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=10,
                        check=False,
                    )
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if os.name == "nt":
            time.sleep(0.25)
        if stdout_fh is not None:
            stdout_fh.close()
        if stderr_fh is not None:
            stderr_fh.close()


@pytest.fixture(scope="function")
def live_client(live_server: dict[str, Any]) -> Iterator[httpx.Client]:
    """Function-scoped real httpx.Client against the live uvicorn server with clean reset."""
    with httpx.Client(base_url=live_server["base_url"], timeout=30.0) as hc:
        reset_resp = hc.post("/api/reset")
        assert reset_resp.status_code == 200, (
            f"Live POST /api/reset failed: {reset_resp.status_code} {reset_resp.text}"
        )
        try:
            yield hc
        finally:
            try:
                hc.post("/api/reset")
            except Exception:
                pass


@pytest.fixture(scope="function")
def open_live_ws(live_server: dict[str, Any]) -> Callable[[str], Any]:
    """Return a context-manager opener for real TCP WebSocket connections via websockets.sync.client."""
    from websockets.sync.client import connect

    def _open(session_id: str) -> Any:
        uri = f"{live_server['ws_base_url']}/ws/voice/{session_id}"
        return connect(uri, open_timeout=10, close_timeout=5)

    return _open
