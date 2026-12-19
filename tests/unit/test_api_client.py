import io
import runpy
import sys
from pathlib import Path

import pytest

CHUNK = b'event: chunk\ndata: {"event_type":"chunk","content":"hello"}\n\n'
END = b'event: completed\ndata: {"event_type":"completed","usage":{}}\n\n'


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (CHUNK + END, 0),
        (CHUNK, 1),
        (b"", 1),
        (END + END, 1),
        (END + CHUNK, 1),
        (b"event: completed\ndata: bad\n\n", 1),
        (END.rstrip(), 1),
        (b'event: error\ndata: {"detail":"failed"}\n\n', 1),
    ],
)
def test_client_requires_terminal_event(
    payload: bytes, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/api_client.py"))
    main = namespace["main"]
    monkeypatch.setitem(main.__globals__, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    monkeypatch.setattr(sys, "argv", ["client", "--stream", "--prompt", "test"])
    assert main() == status
