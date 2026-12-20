"""A small LLM client with two interchangeable backends and an on-disk response cache.

  backend="ollama" (default, recommended by the assignment): talks to an Ollama server
                    over HTTP (http://localhost:11434). Works on the BITS Virtual Lab and Colab.
  backend="hf":     loads the model with Hugging Face transformers in this process.
                    Fallback for machines where Ollama can't be installed.

Every call is deterministic (temperature 0, fixed seed) and cached in a JSONL file, so a
lab session that times out can resume without paying for the same LLM calls again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


def normalize_host(host: str | None) -> str:
    """Turn any common OLLAMA_HOST spelling into a URL the client can call.

    Ollama itself accepts "0.0.0.0:11434", "localhost", ":11434" etc., but `requests` needs a
    scheme and a connectable address. Without this, a perfectly healthy server looks "down"."""
    host = (host or "").strip() or "http://localhost:11434"
    if "://" not in host:
        host = "http://" + host
    scheme, rest = host.split("://", 1)
    rest = rest.rstrip("/")
    if rest.startswith(":"):
        rest = "localhost" + rest
    hostname, _, port = rest.partition(":")
    if hostname in ("0.0.0.0", "", "[::]"):  # bind-all addresses: connect via loopback
        hostname = "localhost"
    return f"{scheme}://{hostname}:{port or '11434'}"


class LLM:
    def __init__(self, model: str, backend: str = "ollama", host: str = "http://localhost:11434",
                 cache_path: str | os.PathLike | None = None, temperature: float = 0.0,
                 seed: int = 42, num_ctx: int = 4096, max_new_tokens: int = 256, timeout: int = 300):
        self.model, self.backend, self.host = model, backend, normalize_host(host)
        self.temperature, self.seed, self.num_ctx = temperature, seed, num_ctx
        self.max_new_tokens, self.timeout = max_new_tokens, timeout
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["response"]
        self._hf = None
        self.n_calls = self.n_cache_hits = 0

    # ------------------------------------------------------------------ public
    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        key = hashlib.sha256(json.dumps(
            [self.backend, self.model, self.temperature, self.seed, self.num_ctx,
             self.max_new_tokens, json_mode, messages],
            sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            self.n_cache_hits += 1
            return self._cache[key]
        self.n_calls += 1
        if self.backend == "ollama":
            out = self._chat_ollama(messages, json_mode)
        elif self.backend == "hf":
            out = self._chat_hf(messages)
        else:
            raise ValueError(f"unknown backend {self.backend!r}")
        self._cache[key] = out
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "response": out}) + "\n")
        return out

    def chat_json(self, messages: list[dict], default=None):
        """Chat and parse a JSON object from the reply (tolerates prose around the JSON)."""
        return parse_json(self.chat(messages, json_mode=True), default)

    # ------------------------------------------------------------------ backends
    def _chat_ollama(self, messages, json_mode):
        import requests

        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature, "seed": self.seed,
                               "num_ctx": self.num_ctx, "num_predict": self.max_new_tokens}}
        if json_mode:
            payload["format"] = "json"
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def _chat_hf(self, messages):
        import torch

        if self._hf is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model)
            model = AutoModelForCausalLM.from_pretrained(
                self.model, torch_dtype="auto",
                device_map="auto" if torch.cuda.is_available() else None)
            self._hf = (tok, model)
        tok, model = self._hf
        # return_dict=True gives the same structure on transformers v4 and v5
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to(model.device)
        torch.manual_seed(self.seed)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_json(text: str, default=None):
    """First JSON object or array in `text`, or `default` if there is none."""
    for candidate in (text, *re.findall(r"(\{.*\}|\[.*\])", text, flags=re.S)):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return default


# ---------------------------------------------------------------------- Ollama helpers
def _find_ollama_binary() -> str | None:
    for cand in (shutil.which("ollama"), Path.home() / "ollama/bin/ollama",
                 Path.home() / ".local/bin/ollama", "/usr/local/bin/ollama"):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def ollama_up(host: str = "http://localhost:11434") -> bool:
    import requests

    try:
        return requests.get(f"{normalize_host(host)}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False


def install_ollama(prefix: str | os.PathLike = Path.home() / "ollama") -> str:
    """Install Ollama into `prefix` (default ~/ollama) without root, apt or systemd.

    Downloads the official Linux release (ollama-linux-<arch>.tar.zst) and unpacks it with the
    `zstd` tool if present, otherwise with the `zstandard` Python package (pip-installed on
    demand). Works the same on the BITS Virtual Lab, Colab and any Linux machine.
    Returns the path of the ollama binary."""
    import platform
    import tarfile

    import requests

    found = _find_ollama_binary()
    if found:
        return found
    if platform.system() != "Linux":
        raise RuntimeError("Automatic install supports Linux only (BITS lab, Colab). On Windows/macOS "
                           "install Ollama from https://ollama.com/download and re-run this cell.")
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
    prefix = Path(prefix)
    prefix.mkdir(parents=True, exist_ok=True)
    archive = prefix / f"ollama-linux-{arch}.tar.zst"
    url = f"https://ollama.com/download/ollama-linux-{arch}.tar.zst"

    print(f"Downloading {url} -> {archive}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done, next_report = int(r.headers.get("content-length", 0)), 0, 0
        with open(archive, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 << 20):
                f.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"  {done/1e6:,.0f} MB" + (f" / {total/1e6:,.0f} MB" if total else ""))
                    next_report += 250e6

    print("Unpacking ...")
    if shutil.which("zstd"):
        subprocess.run(f"zstd -dc '{archive}' | tar -x -C '{prefix}'", shell=True, check=True)
    else:
        try:
            import zstandard
        except ImportError:
            import sys

            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "zstandard"])
            import zstandard
        with open(archive, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                kwargs = {"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}
                tar.extractall(prefix, **kwargs)
    archive.unlink(missing_ok=True)
    binary = prefix / "bin" / "ollama"
    if not binary.exists():
        raise RuntimeError(f"Ollama binary not found after unpacking into {prefix}")
    binary.chmod(0o755)
    print("Installed", binary)
    return str(binary)


def ensure_ollama(models: list[str], host: str = "http://localhost:11434",
                  log_path: str = "ollama_serve.log", auto_install: bool = True) -> None:
    """Install Ollama if missing, start `ollama serve` if not running, pull missing models."""
    import requests

    host = normalize_host(host)
    if not ollama_up(host):
        binary = _find_ollama_binary()
        if binary is None:
            if not auto_install:
                raise RuntimeError("Ollama is not installed (auto_install=False).")
            binary = install_ollama()
        print(f"Starting {binary} serve ...")
        subprocess.Popen([binary, "serve"], stdout=open(log_path, "a"), stderr=subprocess.STDOUT)
        for _ in range(60):
            time.sleep(1)
            if ollama_up(host):
                break
        else:
            raise RuntimeError(f"ollama serve did not come up; see {log_path}")
    have = {m["name"] for m in requests.get(f"{host}/api/tags", timeout=10).json().get("models", [])}
    for m in models:
        if m in have or f"{m}:latest" in have:
            print(f"  model ready: {m}")
            continue
        print(f"  pulling {m} (first time only, several GB) ...")
        last_pct = -10
        with requests.post(f"{host}/api/pull", json={"name": m, "stream": True}, stream=True,
                           timeout=3600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                ev = json.loads(line)
                if "error" in ev:
                    raise RuntimeError(f"pull {m} failed: {ev['error']}")
                if ev.get("total") and ev.get("completed"):
                    pct = int(100 * ev["completed"] / ev["total"])
                    if pct >= last_pct + 10:
                        print(f"    {m}: {pct}% of {ev['total']/1e9:.1f} GB")
                        last_pct = pct
                elif ev.get("status") == "success":
                    print(f"  pulled {m}")
