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

# SFT predates the richer observation and action menu used by online GRPO.
# Keep these prompts independent of the evolving interaction harness.
SYSTEM_PROMPT = (
    "You are an agent in ScienceWorld. Complete the task efficiently. "
    "Output exactly one concrete simulator action per turn and no explanation. "
    "Never output a template containing OBJ. Use the observation and inventory, "
    "and do not repeat an action when it produced the same result."
)


def initial_state_prompt(env, observation, info):
    templates = ", ".join(env.get_possible_actions())
    return (
        f"Task: {info['taskDesc']}\nObservation: {observation}\nInventory: {info['inv']}\n"
        f"Available action templates: {templates}\nChoose the best next action."
    )


def next_state_prompt(
    observation, info, *, previous_action, score_delta, recent_actions
):
    return (
        f"Task: {info['taskDesc']}\nPrevious action: {previous_action}\n"
        f"Result: {observation}\nInventory: {info['inv']}\n"
        f"Current score: {info['score']} (change: {score_delta:+g})\n"
        f"Recent actions: {' -> '.join(recent_actions[-4:])}\n"
        "Choose one concrete next action. If the previous action made no progress, "
        "change the action or target."
    )


ROOT = Path(__file__).resolve().parents[1]
GOLD_SHA256 = "44f300373d14a1134773f5a6a3bd2b393cdffeb97480ab6107c9069e61ab3cbf"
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
    selected_ids=None,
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
        if selected_ids is not None:
            by_id = {
                f"scienceworld-gold-{fold}-{task}-{r['variationIdx']}": r
                for r in candidates
            }
            candidates = [by_id[k] for k in selected_ids if k in by_id]
            max_attempts = per_task = len(candidates)
        for sequence in candidates[:max_attempts]:
            if successes[task] >= per_task:
                break
            for _ in range(3 if selected_ids is not None else 1):
                attempts[task] += 1
                result = replay(env, task, sequence, max_steps)
                if result is not None:
                    break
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
    parser.add_argument(
        "--release",
        action="store_true",
        help="Replay the exact training and development IDs in the archive",
    )
    args = parser.parse_args()
    selected = (
        json.loads((ROOT / "data/splits/scienceworld_sft.json").read_text())
        if args.release
        else {}
    )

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
        if hashlib.sha256(blob).hexdigest() != GOLD_SHA256:
            raise ValueError("Unexpected ScienceWorld gold file")
        DEFAULT_GOLD.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_GOLD.write_bytes(blob)
    if args.release and file_sha256(args.gold_json) != GOLD_SHA256:
        raise ValueError("Unexpected cached ScienceWorld gold file")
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
            selected_ids=selected.get("train", {}).get("ids"),
        )
        validation, validation_stats = build_split(
            env,
            grouped,
            fold="dev",
            per_task=args.validation_per_task,
            max_steps=args.max_steps,
            rng=random.Random(args.seed + 1),
            selected_ids=selected.get("validation", {}).get("ids"),
        )
    finally:
        env.close()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    before_train, before_validation = len(train), len(validation)
    train, train_lengths = filter_by_tokens(train, tokenizer, args.max_length)
    validation, validation_lengths = filter_by_tokens(
        validation, tokenizer, args.max_length
    )

    if args.release:
        for split, rows, stats in [
            ("train", train, train_stats),
            ("validation", validation, validation_stats),
        ]:
            ref = selected[split]
            ids = [r["sample_id"] for r in rows]
            stats["missing_release_ids"] = [k for k in ref["ids"] if k not in ids]
            stats["matches_release_ids"] = ids == ref["ids"]

            def checksum(value):
                return hashlib.sha256(
                    json.dumps(
                        value, separators=(",", ":"), ensure_ascii=False
                    ).encode()
                ).hexdigest()

            messages = [
                [[m["role"], m["content"]] for m in r["messages"]] for r in rows
            ]
            actions = [
                [text for role, text in seq if role == "assistant"] for seq in messages
            ]
            stats["matches_release_actions"] = (
                checksum(actions) == ref["actions_sha256"]
            )
            stats["matches_release_messages"] = (
                checksum(messages) == ref["messages_sha256"]
            )
            if not stats["matches_release_messages"]:
                print(
                    f"WARNING: {split} replay differs from the archive. See manifest.json."
                )
            if not rows:
                raise ValueError(f"No successful trajectories for {split}")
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
            "seed": args.seed if not args.release else None,
            "release_ids": args.release,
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
    if args.release and not all(
        m["matches_release_ids"] for m in (train_stats, validation_stats)
    ):
        raise SystemExit(
            "Missing release trajectories. Check manifest.json and repeat the SFT replay before training."
        )


if __name__ == "__main__":
    main()
