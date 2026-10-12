# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt-in local relay that keeps an OpenAI-protocol model's reasoning visible to the Claude CLI.

Some gateways serve OpenAI-protocol models (glm-5-3 on the SaFE llm-proxy, configured as ``openai/glm-5-3`` on
LiteLLM 1.99) behind an Anthropic endpoint whose translation drops ``reasoning_content``. The CLI then never sees a
thinking block, so it cannot hand the model's earlier reasoning back on the next turn, and every step starts cold.

With ``FORGE_REASONING_PROXY=litellm`` this starts a LiteLLM proxy on localhost that talks to the gateway's OpenAI
endpoint through the ``hosted_vllm`` provider -- which maps ``reasoning_content`` to thinking blocks on the way back
and thinking blocks to ``reasoning_content`` on the way out -- and points the Anthropic line at it. Unset, nothing
changes. It fails loudly rather than falling back, because a silent fallback would invalidate the run it was asked
to measure.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import secrets
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .gateway import normalize_anthropic_base_url, resolve_anthropic_gateway

log = logging.getLogger(__name__)

ENV_SWITCH = "FORGE_REASONING_PROXY"
UPSTREAM_KEY_ENV = "FORGE_REASONING_PROXY_UPSTREAM_KEY"
_SPEC = os.environ.get("FORGE_REASONING_PROXY_SPEC", "litellm[proxy]==1.105.0")
_PORT = int(os.environ.get("FORGE_REASONING_PROXY_PORT", "4011"))
_INSTALL_DIR = Path(os.environ.get("FORGE_REASONING_PROXY_DIR", "/tmp/forge-reasoning-proxy"))
_AUTH_HEADERS = frozenset({"authorization", "x-api-key"})

_started = False


def openai_base(anthropic_base: str) -> str:
    """The gateway's OpenAI-protocol base, derived from its Anthropic base."""
    return normalize_anthropic_base_url(anthropic_base) + "/v1"


def build_config(model: str, api_base: str, headers: dict[str, str]) -> dict:
    """LiteLLM proxy config: ``model`` and any other name routed through ``hosted_vllm``."""
    extra = {name: value for name, value in headers.items() if name.lower() not in _AUTH_HEADERS}

    def route(name: str, upstream: str) -> dict:
        params = {"model": upstream, "api_base": api_base, "api_key": f"os.environ/{UPSTREAM_KEY_ENV}"}
        if extra:
            params["extra_headers"] = dict(extra)
        return {"model_name": name, "litellm_params": params}

    return {
        "model_list": [route(model, f"hosted_vllm/{model}"), route("*", "hosted_vllm/*")],
        # The CLI sends Anthropic-only fields (effort, betas) the OpenAI line cannot take.
        "litellm_settings": {"drop_params": True},
    }


def apply_client_environment(port: int, master_key: str, home: Path | None = None) -> None:
    """Point this process (and every CLI it spawns) at the relay instead of the gateway."""
    local = f"http://127.0.0.1:{port}"
    os.environ["ANTHROPIC_BASE_URL"] = local
    os.environ["ANTHROPIC_AUTH_TOKEN"] = master_key
    if "ANTHROPIC_API_KEY" in os.environ:
        os.environ["ANTHROPIC_API_KEY"] = master_key
    # Installers write the gateway into the CLI's own config too; leaving it would let the CLI bypass the relay.
    cfg = (home or Path.home()) / ".claude" / "config.json"
    if cfg.is_file():
        data = json.loads(cfg.read_text())
        data["primaryApiKey"] = master_key
        data["customApiUrl"] = local
        cfg.write_text(json.dumps(data))


def build_ca_bundle(dest: Path, default_cafile: str) -> str | None:
    """Default roots plus the CAs the deployment already trusts, or None when it adds none.

    Deployments hand the corporate CA to the Node CLI via ``NODE_EXTRA_CA_CERTS``; the relay's pip-installed certifi
    has only public roots, so without this an https gateway fails verification on every call.
    """
    extras = [os.environ.get(name, "").strip() for name in ("SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS")]
    extras = [path for path in dict.fromkeys(extras) if path and Path(path).is_file()]
    if not extras:
        return None
    parts = [Path(default_cafile).read_text()] if default_cafile and Path(default_cafile).is_file() else []
    parts += [Path(path).read_text() for path in extras]
    dest.write_text("\n".join(parts))
    return str(dest)


def _default_cafile() -> str:
    bundled = _INSTALL_DIR / "certifi" / "cacert.pem"
    return str(bundled) if bundled.is_file() else (ssl.get_default_verify_paths().cafile or "")


def check_upstream(local_url: str, key: str, model: str, timeout: float = 120.0) -> None:
    """Send one real request through the relay so a broken upstream fails here, with its own error."""
    body = json.dumps(
        {"model": model, "max_tokens": 64, "messages": [{"role": "user", "content": "Reply with OK."}]}
    ).encode()
    request = urllib.request.Request(
        f"{local_url}/v1/messages",
        data=body,
        method="POST",
        headers={"content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": key},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:1500]
        raise RuntimeError(f"reasoning proxy cannot reach the gateway: HTTP {error.code}: {detail}") from error
    except OSError as error:
        raise RuntimeError(f"reasoning proxy cannot reach the gateway: {error}") from error


def _install() -> None:
    marker = _INSTALL_DIR / ".installed"
    if marker.exists():
        return
    _INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    # --target keeps LiteLLM and its pins out of the interpreter the kernels run on.
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "--target", str(_INSTALL_DIR), _SPEC]
    env = dict(os.environ, PIP_BREAK_SYSTEM_PACKAGES="1")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError(f"reasoning proxy: pip install {_SPEC} failed:\n{result.stderr[-2000:]}")
    marker.touch()


def _wait_healthy(proc: subprocess.Popen, log_path: Path, timeout: float = 240.0) -> None:
    url = f"http://127.0.0.1:{_PORT}/health/liveliness"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"reasoning proxy exited ({proc.returncode}):\n{log_path.read_text()[-3000:]}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    proc.terminate()
    raise RuntimeError(f"reasoning proxy not healthy after {timeout:.0f}s:\n{log_path.read_text()[-3000:]}")


def maybe_start(model: str) -> bool:
    """Start the relay when ``FORGE_REASONING_PROXY`` asks for it; return whether it is in use."""
    global _started
    mode = os.environ.get(ENV_SWITCH, "").strip().lower()
    if not mode:
        return False
    if mode != "litellm":
        raise RuntimeError(f"{ENV_SWITCH}={mode!r} is not supported; the only mode is 'litellm'")
    if _started:
        return True
    gateway = resolve_anthropic_gateway()
    if not gateway.has_endpoint or not gateway.has_key:
        raise RuntimeError(f"{ENV_SWITCH} needs ANTHROPIC_BASE_URL and an Anthropic key to reach the gateway")
    if not model:
        raise RuntimeError(f"{ENV_SWITCH} needs the model name (--model or CLAUDE_MODEL)")

    api_base = openai_base(gateway.base_url)
    _install()
    master_key = "sk-" + secrets.token_hex(24)
    cfg_path = _INSTALL_DIR / "config.json"
    cfg_path.write_text(json.dumps(build_config(model, api_base, gateway.headers)))  # JSON is valid YAML
    log_path = _INSTALL_DIR / "litellm.log"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(p for p in (str(_INSTALL_DIR), os.environ.get("PYTHONPATH", "")) if p),
        LITELLM_MASTER_KEY=master_key,
        **{UPSTREAM_KEY_ENV: os.environ[gateway.key_env]},
    )
    ca_bundle = build_ca_bundle(_INSTALL_DIR / "ca-bundle.pem", _default_cafile())
    if ca_bundle:
        env["SSL_CERT_FILE"] = ca_bundle
    cmd = [sys.executable, "-c", "from litellm.proxy.proxy_cli import run_server; run_server()",
           "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(_PORT)]
    with open(log_path, "ab") as sink:
        proc = subprocess.Popen(cmd, env=env, stdout=sink, stderr=subprocess.STDOUT)
    atexit.register(proc.terminate)
    _wait_healthy(proc, log_path)
    try:
        check_upstream(f"http://127.0.0.1:{_PORT}", master_key, model)
    except RuntimeError:
        proc.terminate()
        raise
    apply_client_environment(_PORT, master_key)
    _started = True
    print(f"  Reasoning proxy: litellm hosted_vllm/{model} -> {api_base} on 127.0.0.1:{_PORT} "
          f"(CA {ca_bundle or 'default'}; log {log_path})", flush=True)
    return True
