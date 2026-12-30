#!/usr/bin/env python3
"""Create veRL parquet files for online ScienceWorld agent training."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/splits"
OUTPUT = ROOT / "data/processed/scienceworld_rl"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def convert(rows: list[dict], split: str) -> pd.DataFrame:
    records = []
    for row in rows:
        task, variation = row["task"], int(row["variation"])
        records.append(
            {
                "data_source": "scienceworld/interactive",
                "prompt": [
                    {
                        "role": "user",
                        "content": "Start the ScienceWorld task and interact until completion.",
                    }
                ],
                "agent_name": "scienceworld_agent",
                "ability": task,
                "reward_model": {"style": "environment", "ground_truth": ""},
                "extra_info": {
                    "sample_id": f"scienceworld-{split}-{task}-{variation}",
                    "task": task,
                    "variation": variation,
                    "split": split,
                    "source": "allenai/ScienceWorld",
                    "package_version": "1.2.3",
                },
            }
        )
    return pd.DataFrame(records)
