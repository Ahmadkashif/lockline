"""Download the models this build adds, check them, and record sizes and hashes.

Everything goes to data/p16_models and is never committed. The big files are
pinned by revision and by SHA-256, so a changed file is an error.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

from p16_agent import CALLER_VOICES, AGENT_VOICE, MODEL_DIR

HUB = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
WHISPER = {"base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c", "tiny.en": "0d3d19a32d3338f10357c0889762bd8d64bbdeba"}
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
KOKORO_REPO, KOKORO_REVISION = "onnx-community/Kokoro-82M-v1.0-ONNX", "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
PINNED_SHA256 = {
    "whisper-base.en/model.bin": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
    "whisper-tiny.en/model.bin": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
}


def wanted() -> dict[str, str]:
    """Local name -> address."""
    files = {}
    for size, revision in WHISPER.items():
        for name in WHISPER_FILES:
            files[f"whisper-{size}/{name}"] = HUB.format(repo=f"Systran/faster-whisper-{size}", revision=revision, file=name)
    for voice in (AGENT_VOICE, *CALLER_VOICES):
        files[f"voices/{voice}.bin"] = HUB.format(repo=KOKORO_REPO, revision=KOKORO_REVISION, file=f"voices/{voice}.bin")
    files["kokoro-8bit.onnx"] = HUB.format(repo=KOKORO_REPO, revision=KOKORO_REVISION, file="onnx/model_quantized.onnx")
    return files


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch() -> dict[str, dict]:
    record = {}
    for name, url in wanted().items():
        path = MODEL_DIR / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(url, part)
            part.rename(path)
        found = sha256(path)
        if PINNED_SHA256.get(name, found) != found:
            raise SystemExit(f"{name}: the hash does not match the pinned one")
        record[name] = {"bytes": path.stat().st_size, "sha256": found, "url": url}
        print(f"{path.stat().st_size / 1e6:8.2f} MB  {found[:16]}  {name}")
    (MODEL_DIR / "manifest.json").write_text(json.dumps(record, indent=1))
    print(f"{sum(r['bytes'] for r in record.values()) / 1e6:8.2f} MB in total")
    return record
