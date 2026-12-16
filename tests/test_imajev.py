"""The imajev decider: screenshots as data URLs, no key, loopback only."""

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest

from freefall.cli import serve_notes
from freefall.config import Config
from freefall.decide import get_decider, imajev
from freefall.decide.base import Question

QUESTIONS = [Question(name="risky", kind="predicate", instructions="Is this step risky?")]


def server(seen):
    def handle(request):
        seen.append((request, json.loads(request.content)))
        return httpx.Response(200, json={"answers": {"risky": {"type": "noul", "noul": 0.82, "abstained": False}}})

    return httpx.MockTransport(handle)


def test_sends_frames_as_images_without_a_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    seen = []
    decider = imajev.ImajevDecider(transport=server(seen))
    frames = [SimpleNamespace(jpeg=bytes([i])) for i in range(3)]

    [answer] = asyncio.run(decider.decide(QUESTIONS, text="click Send", images=frames))

    assert answer.probability == pytest.approx(0.82)
    request, body = seen[0]
    assert str(request.url) == "http://127.0.0.1:8766/v1/systemone"
    assert "authorization" not in request.headers
    assert body["questions"]["risky"]["type"] == "noul"
    # The server reads at most two pictures, so the newest two go.
    assert body["images"] == ["data:image/jpeg;base64," + base64.b64encode(bytes([i])).decode() for i in (1, 2)]
    assert "assets" not in body


@pytest.mark.parametrize("spec", ["imajev", "imajev:imajev-4b", "jev:imajev-4b"])
def test_specs_reach_the_local_server(spec):
    decider = get_decider(spec, Config())
    assert isinstance(decider, imajev.ImajevDecider)
    assert decider.base_url == "http://127.0.0.1:8766/v1"


def test_refuses_a_server_off_this_mac():
    with pytest.raises(ValueError, match="this Mac"):
        imajev.ImajevDecider(base_url="https://example.com/v1")


def test_server_is_left_alone_when_not_ours_or_not_installed(monkeypatch, tmp_path):
    started = []
    monkeypatch.setenv("FREEFALL_IMAJEV_HOME", str(tmp_path))
    monkeypatch.setattr(imajev, "_listening", lambda port: False)
    monkeypatch.setattr(imajev.subprocess, "Popen", lambda *a, **k: started.append(a))
    assert imajev.ensure_server("http://127.0.0.1:9999/v1") == "external"
    assert imajev.ensure_server() == "not installed"
    assert started == []


@pytest.mark.parametrize("spec", ["imajev", "jev:imajev-4b"])
def test_serve_keeps_it_without_any_key(spec, monkeypatch):
    # The brain swaps a keyless cloud decider for the offline one; not this one.
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    cfg = Config()
    cfg.decider = spec
    serve_notes(cfg)
    assert cfg.decider == spec
