"""Recreate the release's joint initialization without importing trained weights."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/Qwen3.5-4B"
DEST = ROOT / "models/Qwen3.5-4B-joint-base"
META_REPO = "fishsure/Qwen3.5-4B-sciknoweval-expert"
METADATA = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)
INDEX = "model.safetensors.index.json"
EXTRA = dict(
    enumerate(
        (
            "<|audio_start|>",
            "<|audio_end|>",
            "<tts_pad>",
            "<tts_text_bos>",
            "<tts_text_eod>",
            "<tts_text_bos_single>",
            "<|audio_pad|>",
        ),
        248070,
    )
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metadata_source():
    local = ROOT / "models" / META_REPO.split("/")[-1]
    if all((local / name).is_file() for name in METADATA):
        return local
    from huggingface_hub import snapshot_download

    rev = json.loads((ROOT / "models.lock.json").read_text())[META_REPO]
    return Path(
        snapshot_download(META_REPO, revision=rev, allow_patterns=list(METADATA))
    )


def validate(base, meta):
    def vocab(path):
        doc = json.loads((path / "tokenizer.json").read_text())
        return doc["model"]["vocab"], {
            t["id"]: t["content"] for t in doc["added_tokens"]
        }

    a, old = vocab(base)
    b, new = vocab(meta)
    if a != b or any(new.get(i) != v for i, v in old.items()) or new != (old | EXTRA):
        raise ValueError("Tokenizer mismatch beyond the known Qwen audio/TTS markers")
    if digest(base / "chat_template.jinja") != digest(meta / "chat_template.jinja"):
        raise ValueError("Chat templates differ")
    src, dst = (
        json.loads((p / "config.json").read_text())["text_config"] for p in (base, meta)
    )
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "vocab_size",
        "head_dim",
    ):
        if src[key] != dst[key]:
            raise ValueError(f"Base and metadata disagree on {key}")
    if dst.get("mtp_num_hidden_layers") != 0:
        raise ValueError("The joint run requires MTP disabled")


def prepare(base, meta, output):
    validate(base, meta)
    shards = set(json.loads((base / INDEX).read_text())["weight_map"].values())
    if not shards or shards != {
        p.name for p in base.glob("*.safetensors") if p.stat().st_size
    }:
        raise ValueError(f"Incomplete Qwen weights at {base}")
    # Only files from the original Qwen snapshot may supply weights.
    links = [INDEX, *sorted(shards)]
    if output.exists():
        if (
            all(
                (output / k).is_symlink()
                and (output / k).resolve() == (base / k).resolve()
                for k in links
            )
            and all(digest(output / k) == digest(meta / k) for k in METADATA)
            and {p.name for p in output.iterdir()} == set(links) | set(METADATA)
        ):
            return
        raise ValueError(f"Existing joint base differs. Move {output} aside and retry.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "view"
        staging.mkdir()
        for name in METADATA:
            shutil.copyfile(meta / name, staging / name)
        for name in links:
            (staging / name).symlink_to(os.path.relpath(base / name, output))
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", type=Path, help="Local reference export with MTP disabled"
    )
    args = parser.parse_args()
    if not (BASE / INDEX).exists():
        parser.error("Run python scripts/download.py Qwen/Qwen3.5-4B first")
    prepare(BASE, args.metadata or metadata_source(), DEST)
    print(f"Qwen weights, release metadata, MTP off: {DEST}")
