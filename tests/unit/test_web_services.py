"""Tests for on-demand local sidecar service management (rsi.web.services)."""

from __future__ import annotations

import pytest

from rsi.web import services


class TestSplitBaseUrl:
    def test_standard_http_url(self) -> None:
        assert services._split_base_url("http://127.0.0.1:11434/v1") == ("127.0.0.1", 11434)

    def test_default_port_when_absent(self) -> None:
        assert services._split_base_url("http://127.0.0.1/v1") == ("127.0.0.1", 11434)

    def test_https_defaults_to_443(self) -> None:
        assert services._split_base_url("https://api.example.com/v1") == ("api.example.com", 443)

    def test_url_without_scheme(self) -> None:
        assert services._split_base_url("127.0.0.1:11434") == ("127.0.0.1", 11434)


class TestLoopbackDetection:
    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
    def test_loopback_hosts(self, host: str) -> None:
        assert services._is_loopback(host) is True

    @pytest.mark.parametrize("host", ["api.deepseek.com", "192.168.1.10"])
    def test_remote_hosts(self, host: str) -> None:
        assert services._is_loopback(host) is False


class TestPidfile:
    def test_pidfile_is_per_host_port(self) -> None:
        a = services._pidfile("http://127.0.0.1:11434/v1")
        b = services._pidfile("http://127.0.0.1:8080/v1")
        assert a != b
        assert "11434" in a.name

    def test_read_pid_missing_file(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(services.Path, "home", lambda: tmp_path)
        assert services._read_pid(tmp_path / "nope.pid") is None

    def test_read_pid_garbage_file(self, tmp_path) -> None:
        bad = tmp_path / "bad.pid"
        bad.write_text("not-a-number")
        assert services._read_pid(bad) is None


class TestRemoteEndpointsAreNeverManaged:
    def test_ensure_running_does_not_spawn_for_remote_host(self) -> None:
        # A remote embedding endpoint must never trigger a local process spawn.
        assert services.ensure_running("http://203.0.113.9:11434/v1", timeout=0.1) is False

    def test_stop_ignores_remote_host(self) -> None:
        assert services.stop("http://203.0.113.9:11434/v1") is False


class TestStopIsSafeWithoutPidfile:
    def test_stop_without_pidfile_returns_false(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(services.Path, "home", lambda: tmp_path)
        assert services.stop("http://127.0.0.1:11434/v1") is False
