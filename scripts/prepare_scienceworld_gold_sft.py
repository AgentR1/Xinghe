#!/usr/bin/env python3
"""Build balanced ScienceWorld SFT trajectories by replaying official gold paths.

The upstream archive contains trajectories produced with an easier simulator setup.
We replay their actions in the project's unsimplified ScienceWorld 1.2.3 environment
and retain only trajectories that still reach score 100. This keeps observations and
inventories aligned with the online RL harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from science_posttrain.scienceworld_harness import (
    SYSTEM_PROMPT,
    initial_state_prompt,
    next_state_prompt,
    refresh_state,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = (
    ROOT / "data/raw/scienceworld_goldpaths/extracted/"
    "goldsequences-0-1-2-3-4-6-7-8-9-10-11-12-13-14-15-16-17-18-19-20-21-22-23-24-25-26-27-28-29.json"
)
DEFAULT_OUTPUT = ROOT / "data/processed/scienceworld_gold_sft"


def canonical_task_name(name: str) -> str:
    name = re.sub(r"^task-[0-9]+[a-z]?-", "", name)
    name = name.replace("(", "").replace(")", "")
    name = name.replace("mendellian", "mendelian")
    return re.sub(r"-+", "-", name).strip("-")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replay(
    env, task: str, sequence: dict, max_steps: int
) -> tuple[list[dict], dict] | None:
    variation = int(sequence["variationIdx"])
    env.load(task, variation, "", generateGoldPath=False)
    observation, info = env.reset()
    info = refresh_state(env, observation, info)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_state_prompt(env, observation, info)},
    ]
    actions: list[str] = []
    score = int(info.get("score", 0))

    for step in sequence["path"][:max_steps]:
        action = str(step["action"]).strip()
        messages.append({"role": "assistant", "content": action})
        actions.append(action)
        observation, score_delta, done, info = env.step(action)
        score = int(info.get("score", 0))
        if score >= 100:
            return messages, {
                "task": task,
                "variation": variation,
                "steps": len(actions),
                "score": score,
            }
        if done:
            return None
        info = refresh_state(env, observation, info)
        messages.append(
            {
                "role": "user",
                "content": next_state_prompt(
                    observation,
                    info,
                    previous_action=action,
                    score_delta=score_delta,
                    recent_actions=actions,
                ),
            }
        )
    return None


def build_split(
    env,
    grouped: dict[str, list[dict]],
    *,
    fold: str,
    per_task: int,
    max_steps: int,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    attempts = Counter()
    successes = Counter()
    for task in sorted(grouped):
        candidates = [
            row
            for row in grouped[task]
            if row["fold"] == fold and len(row["path"]) <= max_steps
        ]
        rng.shuffle(candidates)
        max_attempts = max(per_task * 8, per_task)
        for sequence in candidates[:max_attempts]:
            if successes[task] >= per_task:
                break
            attempts[task] += 1
            result = replay(env, task, sequence, max_steps)
            if result is None:
                continue
            messages, metadata = result
            successes[task] += 1
            records.append(
                {
                    "sample_id": (
                        f"scienceworld-gold-{fold}-{task}-{metadata['variation']}"
                    ),
                    "messages": messages,
                    "source": "allenai/ScienceWorld goldpaths replayed in ScienceWorld 1.2.3",
                    "split": fold,
                    **metadata,
                }
            )
        print(
            f"{fold}: {task}: {successes[task]}/{attempts[task]} successful replays",
            flush=True,
        )
    stats = {
        "fold": fold,
        "rows": len(records),
        "tasks": len(successes),
        "attempts_by_task": dict(sorted(attempts.items())),
        "successes_by_task": dict(sorted(successes.items())),
    }
    return records, stats


def filter_by_tokens(
    records: list[dict], tokenizer, max_length: int
) -> tuple[list[dict], list[int]]:
    kept: list[dict] = []
    lengths: list[int] = []
    for row in records:
        token_ids = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        if isinstance(token_ids, Mapping):
            token_ids = token_ids["input_ids"]
        if len(token_ids) <= max_length:
            kept.append(row)
            lengths.append(len(token_ids))
    return kept, lengths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-json", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", default="models/Qwen3.5-4B")
    parser.add_argument("--train-per-task", type=int, default=8)
    parser.add_argument("--validation-per-task", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    from scienceworld import ScienceWorldEnv

    if not args.gold_json.exists() and args.gold_json == DEFAULT_GOLD:
        from io import BytesIO
        from urllib.request import urlopen
        from zipfile import ZipFile

        url = "https://raw.githubusercontent.com/allenai/ScienceWorld/e8216d6044e8e39be9fcb185e3b2dfb602584b52/goldpaths/goldpaths-all.zip"
        with (
            urlopen(url, timeout=120) as response,
            ZipFile(BytesIO(response.read())) as z,
        ):
            blob = z.read(DEFAULT_GOLD.name)
        if (
            hashlib.sha256(blob).hexdigest()
            != "44f300373d14a1134773f5a6a3bd2b393cdffeb97480ab6107c9069e61ab3cbf"
        ):
            raise ValueError("Unexpected ScienceWorld gold file")
        DEFAULT_GOLD.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_GOLD.write_bytes(blob)
    raw = json.loads(args.gold_json.read_text())
    grouped: dict[str, list[dict]] = defaultdict(list)
    for task_data in raw.values():
        task = canonical_task_name(task_data["taskName"])
        grouped[task].extend(task_data["goldActionSequences"])

    env = ScienceWorldEnv(envStepLimit=args.max_steps)
    try:
        train, train_stats = build_split(
            env,
            grouped,
            fold="train",
            per_task=args.train_per_task,
            max_steps=args.max_steps,
            rng=random.Random(args.seed),
        )
        validation, validation_stats = build_split(
            env,
            grouped,
            fold="dev",
            per_task=args.validation_per_task,
            max_steps=args.max_steps,
            rng=random.Random(args.seed + 1),
        )
    finally:
        env.close()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    before_train, before_validation = len(train), len(validation)
    train, train_lengths = filter_by_tokens(train, tokenizer, args.max_length)
    validation, validation_lengths = filter_by_tokens(
        validation, tokenizer, args.max_length
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train).to_parquet(args.output_dir / "train.parquet", index=False)
    pd.DataFrame(validation).to_parquet(
        args.output_dir / "validation.parquet", index=False
    )
    manifest = {
        "source": "allenai/ScienceWorld official goldpaths",
        "source_sha256": file_sha256(args.gold_json),
        "environment": "ScienceWorld 1.2.3, no simplifications",
        "selection": {
            "train_per_task": args.train_per_task,
            "validation_per_task": args.validation_per_task,
            "max_steps": args.max_steps,
            "max_length": args.max_length,
            "seed": args.seed,
        },
        "train": train_stats
        | {
            "rows_before_token_filter": before_train,
            "rows_after_token_filter": len(train),
            "max_tokens": max(train_lengths, default=0),
        },
        "validation": validation_stats
        | {
            "rows_before_token_filter": before_validation,
            "rows_after_token_filter": len(validation),
            "max_tokens": max(validation_lengths, default=0),
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
