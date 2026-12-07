import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "FPGA_App" / "server"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_final_mobile_server_accepts_alert_and_reports_fall():
    port = free_port()
    server = subprocess.Popen(
        ["node", "server.js"],
        cwd=SERVER_DIR,
        env={**os.environ, "PORT": str(port)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(base_url + "/status", timeout=0.5):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("Final mobile server did not start")

        request = urllib.request.Request(
            base_url + "/simulate-fall",
            data=json.dumps({
                "type": "BED_ALERT",
                "class_id": 2,
                "label": "UNSAFE",
                "unsafe_count": 5,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=2) as response:
            result = json.loads(response.read().decode("utf-8"))
        assert result["success"] is True

        with urllib.request.urlopen(base_url + "/status", timeout=2) as response:
            status = json.loads(response.read().decode("utf-8"))
        assert status["isFalling"] is True
    finally:
        server.terminate()
        server.wait(timeout=3)
