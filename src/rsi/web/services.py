"""On-demand lifecycle for local sidecar services (currently: the Ollama embedding server).

The RSI web UI talks to a local Ollama instance for dense embeddings (see
``RSI_EMBEDDING_BASE_URL``). Rather than running Ollama as an always-on daemon,
the UI starts it on demand and lets it idle out afterwards.

Design notes:
- Standard library only, so this never becomes an import-time dependency.
- Every entry point is best-effort: if Ollama is missing or fails to start we log
  a warning and let the caller continue, because ``build_embedding_provider``
  already falls back to the zero-dependency local embedder.
- ``stop`` only ever kills a process this module started, tracked via a pidfile.
  It never touches an Ollama the user started themselves.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Ollama only binds loopback for our purposes; a non-loopback host is assumed to be
# a remote server we must not try to spawn locally.
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}

_STARTUP_TIMEOUT_SECONDS = 30.0
_POLL_INTERVAL_SECONDS = 0.25


def _split_base_url(base_url: str) -> tuple[str, int]:
    """Extract (host, port) from an OpenAI-compatible base URL without importing urllib.parse extras."""
    from urllib.parse import urlsplit

    parts = urlsplit(base_url if "://" in base_url else f"http://{base_url}")
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 11434)
    return host, port


def _pidfile(base_url: str) -> Path:
    host, port = _split_base_url(base_url)
    slug = f"{host}_{port}".replace(":", "_").replace(".", "_")
    return Path.home() / ".cache" / "rsi" / f"ollama-{slug}.pid"


def _is_loopback(host: str) -> bool:
    return host in _LOOPBACK_HOSTS


def probe(host: str, port: int, timeout: float = 1.0) -> bool:
    """Return True when something is already serving the Ollama HTTP API."""
    url = f"http://{host}:{port}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _read_pid(pidfile: Path) -> Optional[int]:
    try:
        return int(pidfile.read_text().strip())
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_until_ready(host: str, port: int, process: subprocess.Popen, timeout: float) -> bool:
    """Poll the API until it answers, the process dies, or we run out of time."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe(host, port, timeout=1.0):
            return True
        if process.poll() is not None:
            logger.warning("ollama exited during startup with code %s", process.returncode)
            return False
        time.sleep(_POLL_INTERVAL_SECONDS)
    return False


def ensure_running(base_url: str, timeout: float = _STARTUP_TIMEOUT_SECONDS) -> bool:
    """Make sure an Ollama server is reachable at ``base_url``, starting one if needed.

    Returns True when the API is reachable. Returns False (never raises) when the
    server is remote, missing, or failed to start -- callers should fall back.
    """
    host, port = _split_base_url(base_url)

    if not _is_loopback(host):
        # Remote embedding endpoint: nothing local to manage.
        return probe(host, port)

    if probe(host, port):
        logger.debug("ollama already listening on %s:%s", host, port)
        return True

    executable = shutil.which("ollama") or str(Path.home() / ".local" / "bin" / "ollama")
    if not Path(executable).exists():
        logger.warning("ollama not found at %s; falling back to local embeddings", executable)
        return False

    pidfile = _pidfile(base_url)
    pidfile.parent.mkdir(parents=True, exist_ok=True)

    # A stale pidfile from a previous run must not block a fresh start.
    stale = _read_pid(pidfile)
    if stale is not None and not _pid_alive(stale):
        pidfile.unlink(missing_ok=True)

    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"{host}:{port}"
    # Idle out quickly: this server exists only to serve the UI's embeddings.
    env.setdefault("OLLAMA_KEEP_ALIVE", "5m")

    logger.info("starting ollama on %s:%s", host, port)
    try:
        process = subprocess.Popen(
            [executable, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # detach from the CLI's process group / Ctrl-C
        )
    except OSError as exc:
        logger.warning("failed to spawn ollama: %s", exc)
        return False

    pidfile.write_text(str(process.pid))

    if _wait_until_ready(host, port, process, timeout):
        return True

    logger.warning("ollama did not become ready within %.0fs", timeout)
    stop(base_url)
    return False


def stop(base_url: str) -> bool:
    """Stop the Ollama process this module started, if it is still ours.

    Leaves an externally-managed Ollama untouched. Returns True if a process was stopped.
    """
    host, port = _split_base_url(base_url)
    if not _is_loopback(host):
        return False

    pidfile = _pidfile(base_url)
    pid = _read_pid(pidfile)
    if pid is None:
        return False

    if not _pid_alive(pid):
        pidfile.unlink(missing_ok=True)
        return False

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        logger.warning("failed to stop ollama pid %s: %s", pid, exc)
        return False

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            break
        time.sleep(_POLL_INTERVAL_SECONDS)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    pidfile.unlink(missing_ok=True)
    logger.info("stopped ollama pid %s", pid)
    return True
