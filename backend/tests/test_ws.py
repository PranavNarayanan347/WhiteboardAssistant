"""Step 1: the socket accepts the §4 message shapes and survives garbage."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.protocol import ProtocolError, parse_client_message


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_hello_assigns_session(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        msg = ws.receive_json()
        assert msg["type"] == "ready"
        assert msg["session_id"].startswith("s_")


def test_hello_honours_client_session_id(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_resumed"})
        assert ws.receive_json()["session_id"] == "s_resumed"


def test_ping_pong(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_frame_is_accepted(client: TestClient) -> None:
    image = base64.b64encode(b"not-really-a-jpeg").decode()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        ws.receive_json()
        ws.send_json({"type": "frame", "ts": 1733680000, "image": image})
        assert ws.receive_json()["type"] == "status"


def test_malformed_message_errors_without_closing(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "frame"})  # missing required `image`
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "image" in err["message"]

        # socket is still usable
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_unknown_type_errors(client: TestClient) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "launch_missiles"})
        assert ws.receive_json()["type"] == "error"


# -- parser unit tests -----------------------------------------------------


def test_parse_defaults_ts() -> None:
    msg = parse_client_message({"type": "frame", "image": "abc"})
    assert msg.ts > 0
    assert msg.manual is False


def test_parse_rejects_non_dict() -> None:
    with pytest.raises(ProtocolError):
        parse_client_message(["hello"])
