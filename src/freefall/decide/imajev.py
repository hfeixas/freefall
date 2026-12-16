"""Imajev: an open, image-capable decision model served on this Mac.

`decider = "imajev"` (or `jev:imajev-4b`). It speaks Jev's POST /systemone,
with two differences from TypeSafe's service: screenshots go in `images` as
data URLs, and no key is needed. Only a loopback server is accepted, so
screenshots never leave this Mac through this decider.

Install it with `scripts/imajev.sh install`. When it is installed, the brain
starts the server itself and stops it on exit.
"""

from __future__ import annotations

import base64
import os
import socket
import subprocess
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from ..config import _is_loopback
from .structured import answers, levels, validate

DEFAULT_BASE_URL = "http://127.0.0.1:8766/v1"
SERVER_PORT = 8766  # the port scripts/imajev.sh serves on
MAX_IMAGES = 2  # the server refuses more

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "imajev.sh"
LOG = Path.home() / "Library" / "Logs" / "Freefall" / "imajev.log"

_child: subprocess.Popen | None = None


def install_dir() -> Path:
    env = os.environ.get("FREEFALL_IMAJEV_HOME")
    return Path(env) if env else Path.home() / "Library" / "Application Support" / "Freefall" / "imajev"


def installed() -> bool:
    home = install_dir()
    return (
        SCRIPT.is_file()
        and (home / "venv" / "bin" / "python").exists()
        and (home / "code" / "artifacts" / "model-qwen4b.json").is_file()
    )


def _listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def ensure_server(base_url: str = DEFAULT_BASE_URL) -> str:
    """Start the installed server when nothing answers. Returns what happened:
    "running", "started", "starting", "not installed" or "external" (a server
    address this process does not manage)."""
    global _child
    parts = urlsplit(base_url)
    if parts.port != SERVER_PORT or not _is_loopback(parts.hostname):
        return "external"
    if _listening(SERVER_PORT):
        return "running"
    if _child is not None and _child.poll() is None:
        return "starting"
    if not installed():
        return "not installed"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "ab") as log:
        _child = subprocess.Popen(
            ["/bin/sh", str(SCRIPT), "serve", "--parent", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    return "started"


class ImajevDecider:
    def __init__(self, model="imajev-4b", *, base_url=DEFAULT_BASE_URL, transport=None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        parts = urlsplit(self.base_url)
        if parts.scheme not in ("http", "https") or not _is_loopback(parts.hostname):
            raise ValueError("the imajev decider only talks to a server on this Mac (127.0.0.1)")
        self.transport = transport  # tests
        self.name = f"imajev:{model}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        start = perf_counter()
        items = {}
        for q in questions:
            item = {"instructions": q.instructions, "type": q.kind}
            if q.kind == "predicate":
                item["type"] = "noul"
            elif q.kind == "choice":
                item["criteria"] = {option: option for option in q.options}
            else:
                item["criteria"] = levels(q)
            items[q.name] = item
        body = {
            "model": self.model,
            "state": {"text": text, "context": state or {}},
            "questions": items,
            "images": [
                "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode("ascii") for f in list(images)[-MAX_IMAGES:]
            ],
        }
        try:
            # trust_env=False: a system proxy must never see these screenshots.
            async with httpx.AsyncClient(timeout=30, trust_env=False, transport=self.transport) as client:
                response = await client.post(f"{self.base_url}/systemone", json=body)
                response.raise_for_status()
        except httpx.ConnectError:
            if self.transport is None:
                ensure_server(self.base_url)  # it was not up yet, or it died
            raise
        rows = []
        for name, row in response.json()["answers"].items():
            if row["type"] == "noul":
                row = {"type": "predicate", "probability": row["noul"]}
            rows.append(dict(row, name=name))
        return answers(questions, rows, self.name, start)


def create(model, config):
    return ImajevDecider(model or "imajev-4b", base_url=config.base_url("imajev") or DEFAULT_BASE_URL)
