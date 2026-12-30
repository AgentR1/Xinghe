"""Download pinned local Hugging Face snapshots. Verify the release shards."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "models.lock.json").read_text())


def verify(directory):
    hashes = json.loads((ROOT / "data/evaluation.json").read_text())[
        "model_weight_sha256"
    ]
    if set(hashes) != {p.name for p in directory.glob("*.safetensors")}:
        raise ValueError("Unexpected weight shard set")
    for name, expected in hashes.items():
        with (directory / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Bad release SHA-256 for {name}")
        print(f"Verified {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "repo", nargs="?", choices=list(MODELS), default="USTC-AGI/Xinghe-X1-4B"
    )
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="Download only the Qwen tokenizer and configuration for CPU replay",
    )
    p.add_argument(
        "--verify-rebuild",
        type=Path,
        metavar="DIR",
        help="Compare a local rebuild with the published Xinghe weight files, offline",
    )
    args = p.parse_args()
    if args.verify_rebuild:
        if (
            args.tokenizer_only
            or args.verify_only
            or args.repo != "USTC-AGI/Xinghe-X1-4B"
        ):
            p.error("Use --verify-rebuild DIR on its own")
        verify(args.verify_rebuild)
        return
    if args.tokenizer_only and (args.verify_only or args.repo != "Qwen/Qwen3.5-4B"):
        p.error("--tokenizer-only is only for downloading Qwen/Qwen3.5-4B")
    folder = ROOT / "models" / args.repo.split("/")[-1]
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.repo,
            revision=MODELS[args.repo],
            local_dir=folder,
            allow_patterns=[
                "config.json",
                "tokenizer*.json",
                "chat_template.jinja",
                "merges.txt",
                "vocab.json",
            ]
            if args.tokenizer_only
            else None,
        )
    if args.repo == "USTC-AGI/Xinghe-X1-4B":
        verify(folder)
    elif args.verify_only:
        p.error("--verify-only applies only to Xinghe-X1-4B")
    print(folder)


if __name__ == "__main__":
    main()
