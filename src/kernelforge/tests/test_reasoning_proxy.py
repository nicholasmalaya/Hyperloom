# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The opt-in reasoning relay must stay inert unless asked, and when asked must route the
Claude CLI through a local LiteLLM that keeps the model's reasoning."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kernelforge.llm import reasoning_proxy as rp

GW = "http://gw.example:8088/api/v1/llm-proxy"


def test_switch_unset_is_a_no_op(monkeypatch):
    monkeypatch.delenv(rp.ENV_SWITCH, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", GW)
    assert rp.maybe_start("glm-5-3") is False
    assert rp.os.environ["ANTHROPIC_BASE_URL"] == GW


def test_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv(rp.ENV_SWITCH, "something-else")
    with pytest.raises(RuntimeError, match="litellm"):
        rp.maybe_start("glm-5-3")


def test_missing_gateway_is_refused(monkeypatch):
    monkeypatch.setenv(rp.ENV_SWITCH, "litellm")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_BASE_URL"):
        rp.maybe_start("glm-5-3")


def test_config_uses_the_reasoning_aware_provider_on_the_openai_line():
    cfg = rp.build_config("glm-5-3", GW + "/v1", {"x-litellm-tags": "app:kernel-arena", "x-api-key": "secret"})
    routes = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    # hosted_vllm maps reasoning_content <-> thinking blocks; the openai provider drops it.
    assert routes["glm-5-3"]["model"] == "hosted_vllm/glm-5-3"
    assert routes["glm-5-3"]["api_base"] == GW + "/v1"
    assert routes["glm-5-3"]["api_key"] == f"os.environ/{rp.UPSTREAM_KEY_ENV}"
    # Attribution headers reach the gateway; credentials never ride along as headers.
    assert routes["glm-5-3"]["extra_headers"] == {"x-litellm-tags": "app:kernel-arena"}
    assert routes["*"]["model"] == "hosted_vllm/*"
    assert cfg["litellm_settings"]["drop_params"] is True


def test_openai_base_is_derived_from_the_anthropic_base():
    assert rp.openai_base(GW) == GW + "/v1"
    assert rp.openai_base(GW + "/v1") == GW + "/v1"
    assert rp.openai_base(GW + "/v1/messages/") == GW + "/v1"


def test_client_environment_points_the_cli_at_the_relay(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", GW)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "gateway-key")
    cfg = tmp_path / ".claude" / "config.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"primaryApiKey": "gateway-key", "customApiUrl": GW, "theme": "dark"}))

    rp.apply_client_environment(4011, "sk-local", home=tmp_path)

    assert rp.os.environ["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4011"
    assert rp.os.environ["ANTHROPIC_AUTH_TOKEN"] == "sk-local"
    assert rp.os.environ["ANTHROPIC_API_KEY"] == "sk-local"
    written = json.loads(cfg.read_text())
    assert written == {"primaryApiKey": "sk-local", "customApiUrl": "http://127.0.0.1:4011", "theme": "dark"}


def test_client_environment_without_a_cli_config_file(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rp.apply_client_environment(4011, "sk-local", home=tmp_path)
    assert rp.os.environ["ANTHROPIC_AUTH_TOKEN"] == "sk-local"
    assert "ANTHROPIC_API_KEY" not in rp.os.environ
    assert not (tmp_path / ".claude").exists()


def test_ca_bundle_trusts_what_the_cli_trusts(monkeypatch, tmp_path):
    # KAC trusts the gateway's corporate CA through NODE_EXTRA_CA_CERTS only; the relay's
    # pip-installed certifi does not know it, so every upstream call failed TLS verification.
    roots = tmp_path / "cacert.pem"
    roots.write_text("PUBLIC-ROOTS\n")
    corporate = tmp_path / "amd-ca-bundle.crt"
    corporate.write_text("CORPORATE-CA\n")
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", str(corporate))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    bundle = rp.build_ca_bundle(tmp_path / "bundle.pem", str(roots))

    text = (tmp_path / "bundle.pem").read_text()
    assert bundle == str(tmp_path / "bundle.pem")
    assert "PUBLIC-ROOTS" in text and "CORPORATE-CA" in text


def test_ca_bundle_is_left_alone_without_extra_cas(monkeypatch, tmp_path):
    roots = tmp_path / "cacert.pem"
    roots.write_text("PUBLIC-ROOTS\n")
    monkeypatch.delenv("NODE_EXTRA_CA_CERTS", raising=False)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    assert rp.build_ca_bundle(tmp_path / "bundle.pem", str(roots)) is None
    assert not (tmp_path / "bundle.pem").exists()


def _serve(status: int, body: bytes):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_upstream_check_surfaces_the_real_error():
    # Without it the only symptom was the CLI probe timing out 60s later.
    server = _serve(500, b'{"error":{"message":"SSLCertVerificationError CERTIFICATE_VERIFY_FAILED"}}')
    try:
        with pytest.raises(RuntimeError, match="CERTIFICATE_VERIFY_FAILED"):
            rp.check_upstream(f"http://127.0.0.1:{server.server_port}", "sk-local", "glm-5-3")
    finally:
        server.shutdown()


def test_upstream_check_passes_on_a_reply():
    server = _serve(200, b'{"content":[{"type":"text","text":"OK"}]}')
    try:
        rp.check_upstream(f"http://127.0.0.1:{server.server_port}", "sk-local", "glm-5-3")
    finally:
        server.shutdown()
