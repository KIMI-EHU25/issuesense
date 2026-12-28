from __future__ import annotations

import hashlib
import http.server
import io
import ssl
import threading
import urllib.request
from pathlib import Path

import pytest

from issuesense.embeddings.download import download_model, file_url
from issuesense.embeddings.registry import MODEL_SPECS, ModelFile, ModelSpec, verify_model_files


class _Response:
    def __init__(self, payload: bytes, status: int) -> None:
        self._payload = memoryview(payload)
        self._offset = 0
        self.status = status

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._payload) - self._offset
        end = min(len(self._payload), self._offset + size)
        value = bytes(self._payload[self._offset : end])
        self._offset = end
        return value


class _Opener:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.requests: list[tuple[str, str | None]] = []

    def __call__(self, request: urllib.request.Request, timeout: int = 0) -> _Response:
        del timeout
        header = request.get_header("Range")
        self.requests.append((request.full_url, header))
        data = self.payloads[request.full_url]
        if header and header.startswith("bytes="):
            start = int(header.split("=", 1)[1].split("-", 1)[0])
            return _Response(data[start:], 206)
        return _Response(data, 200)


def _spec() -> ModelSpec:
    files = (
        ModelFile("1_Pooling/config.json", 6, hashlib.sha256(b"config").hexdigest()),
        ModelFile("weights.bin", 11, hashlib.sha256(b"0123456789x").hexdigest()),
    )
    return ModelSpec(
        key="granite",
        repository="invented/model",
        revision="abc123",
        folder="invented-model",
        dimensions=2,
        licence="Apache-2.0",
        files=files,
    )


def _payloads(spec: ModelSpec) -> dict[str, bytes]:
    return {
        file_url(spec, item, base_url="https://example.test"): b"config"
        if item.name.endswith("config.json")
        else b"0123456789x"
        for item in spec.files
    }


def test_download_can_resume_partial_with_range_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    folder = tmp_path / spec.folder
    folder.mkdir(parents=True)
    partial = b"01234"
    (folder / "weights.bin.part").write_bytes(partial)
    opener = _Opener(_payloads(spec))
    output = io.StringIO()
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=output,
            opener=opener,
            base_url="https://example.test",
        )
        == 0
    )
    assert (folder / "weights.bin").read_bytes() == b"0123456789x"
    assert (folder / "1_Pooling" / "config.json").read_bytes() == b"config"
    assert any(header == f"bytes={len(partial)}-" for _url, header in opener.requests)
    assert verify_model_files(tmp_path, spec)
    assert "resuming weights.bin" in output.getvalue()


def test_download_refuses_wrong_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    payloads = _payloads(spec)
    for url in list(payloads):
        payloads[url] = b"x" * len(payloads[url])
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=io.StringIO(),
            opener=_Opener(payloads),
            base_url="https://example.test",
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "SHA-256 mismatch" in captured.err
    assert not (tmp_path / spec.folder / "1_Pooling" / "config.json").exists()


def test_download_confirmation_can_cancel_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    called: list[object] = []

    def opener(*args: object, **kwargs: object) -> _Response:
        called.append((args, kwargs))
        raise AssertionError("network must not be used after cancel")

    output = io.StringIO()
    assert (
        download_model(
            models_dir=tmp_path,
            yes=False,
            output=output,
            input_fn=lambda prompt: "n",
            opener=opener,
            base_url="https://example.test",
        )
        == 0
    )
    assert called == []
    assert "Model: granite" in output.getvalue()
    assert "Source:" in output.getvalue()
    assert "Size:" in output.getvalue()
    assert "Licence: Apache-2.0" in output.getvalue()
    assert "cancelled" in output.getvalue().lower()
    # An empty folder would hide the clear message "model directory is missing".
    assert not (tmp_path / spec.folder).exists()


def test_download_without_a_terminal_names_the_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)

    def nobody(_prompt: str) -> str:
        raise EOFError

    code = download_model(models_dir=tmp_path, yes=False, output=io.StringIO(), input_fn=nobody)
    assert code == 1
    assert "--yes" in capsys.readouterr().err
    assert not (tmp_path / spec.folder).exists()


def test_a_damaged_file_is_named_with_the_remedy_and_the_remedy_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)

    def download() -> int:
        return download_model(
            models_dir=tmp_path,
            yes=True,
            output=io.StringIO(),
            opener=_Opener(_payloads(spec)),
            base_url="https://example.test",
        )

    assert download() == 0
    damaged = tmp_path / spec.folder / "weights.bin"
    damaged.write_bytes(b"0123456789xx")
    assert download() == 1
    message = capsys.readouterr().err
    assert "weights.bin; delete this file and run the download again" in message
    damaged.unlink()
    assert download() == 0
    assert verify_model_files(tmp_path, spec)


def test_download_wrong_size_reports_size_not_only_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    payloads = _payloads(spec)
    first = file_url(spec, spec.files[0], base_url="https://example.test")
    payloads[first] = b"bad"
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=io.StringIO(),
            opener=_Opener(payloads),
            base_url="https://example.test",
        )
        == 1
    )
    error = capsys.readouterr().err
    assert "downloaded model file has the wrong size" in error
    assert "SHA-256 mismatch" not in error
    assert not (tmp_path / spec.folder / spec.files[0].name).exists()


class _FlakyOpener:
    def __init__(self, base: _Opener, fail: int, error: BaseException | None = None) -> None:
        self.base = base
        self.fail = fail
        self.calls = 0
        self.error = error or ConnectionResetError("reset")

    def __call__(self, request: urllib.request.Request, timeout: int = 0) -> _Response:
        self.calls += 1
        if self.calls <= self.fail:
            raise self.error
        return self.base(request, timeout)


def test_download_retries_network_error_same_file_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    base = _Opener(_payloads(spec))
    opener = _FlakyOpener(base, fail=2)
    delays: list[float] = []
    output = io.StringIO()
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=output,
            opener=opener,
            base_url="https://example.test",
            sleep=delays.append,
        )
        == 0
    )
    assert opener.calls == 4
    assert delays == [2.0, 5.0]
    text = output.getvalue()
    assert "retry 1/5" in text and "retry 2/5" in text and "same file" in text
    assert verify_model_files(tmp_path, spec)


def test_download_network_error_stops_after_five_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    opener = _FlakyOpener(_Opener(_payloads(spec)), fail=99)
    delays: list[float] = []
    output = io.StringIO()
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=output,
            opener=opener,
            base_url="https://example.test",
            sleep=delays.append,
        )
        == 1
    )
    assert opener.calls == 6
    assert delays == [2.0, 5.0, 10.0, 20.0, 30.0]
    assert "retry 5/5" in output.getvalue()
    assert "network error" in capsys.readouterr().err


def test_download_wrong_hash_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    payloads = _payloads(spec)
    for url in list(payloads):
        payloads[url] = b"x" * len(payloads[url])
    opener = _Opener(payloads)
    delays: list[float] = []
    output = io.StringIO()
    assert (
        download_model(
            models_dir=tmp_path,
            yes=True,
            output=output,
            opener=opener,
            base_url="https://example.test",
            sleep=delays.append,
        )
        == 1
    )
    assert len(opener.requests) == 1
    assert delays == []
    assert "retry" not in output.getvalue()
    assert "SHA-256 mismatch" in capsys.readouterr().err


class _BreakingServer:
    """A real local server that closes the connection in the middle of the first answers."""

    def __init__(self, payloads: dict[str, bytes], breaks: int) -> None:
        requests: list[tuple[str, str | None]] = []
        left = [breaks]

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                data = next(body for url, body in payloads.items() if url.endswith(self.path))
                wanted = self.headers.get("Range")
                requests.append((self.path.rsplit("/", 1)[-1], wanted))
                start = int(wanted.split("=")[1].split("-")[0]) if wanted else 0
                body = data[start:]
                self.send_response(206 if wanted else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if left[0] and len(body) > 1:
                    left[0] -= 1
                    self.wfile.write(body[: len(body) // 2])
                    self.close_connection = True
                else:
                    self.wfile.write(body)

        self.requests = requests
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_download_continues_after_the_connection_ends_in_the_middle_of_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    server = _BreakingServer(_payloads(spec), breaks=2)
    delays: list[float] = []
    output = io.StringIO()
    try:
        code = download_model(
            models_dir=tmp_path,
            yes=True,
            output=output,
            base_url=server.url,
            sleep=delays.append,
        )
    finally:
        server.close()
    assert code == 0
    assert delays == [2.0, 5.0]
    first = server.requests[0][0]
    assert server.requests[0] == (first, None)
    assert server.requests[1][0] == first and server.requests[1][1] is not None
    assert verify_model_files(tmp_path, spec)


def test_download_retries_broken_tls_while_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    monkeypatch.setitem(MODEL_SPECS, "granite", spec)
    base = _Opener(_payloads(spec))
    breaks = [1]

    class _BrokenOnce(_Response):
        def read(self, size: int = -1) -> bytes:
            if breaks[0]:
                breaks[0] -= 1
                raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
            return super().read(size)

    def opener(request: urllib.request.Request, timeout: int = 0) -> _Response:
        response = base(request, timeout)
        response.__class__ = _BrokenOnce
        return response

    delays: list[float] = []
    code = download_model(
        models_dir=tmp_path,
        yes=True,
        output=io.StringIO(),
        opener=opener,
        base_url="https://example.test",
        sleep=delays.append,
    )
    assert code == 0
    assert delays == [2.0]
    assert verify_model_files(tmp_path, spec)
