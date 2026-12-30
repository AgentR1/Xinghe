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
    args = p.parse_args()
    folder = ROOT / "models" / args.repo.split("/")[-1]
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.repo, revision=MODELS[args.repo], local_dir=folder
        )
    if args.repo == "USTC-AGI/Xinghe-X1-4B":
        verify(folder)
    elif args.verify_only:
        p.error("--verify-only applies only to Xinghe-X1-4B")
    print(folder)


if __name__ == "__main__":
    main()
