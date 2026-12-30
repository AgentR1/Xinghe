"""Prepare paper-style GRPO data and a small balanced validation subset."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/sciknoweval_l3_mcq_v2"


def main() -> None:
    train = pd.read_parquet(BASE / "rlvr_train.parquet")
    val = pd.read_parquet(BASE / "rlvr_validation.parquet")
    assert len(train) == 3234 and len(val) == 404
    train_ids = {row["sample_id"] for row in train["extra_info"]}
    val_ids = {row["sample_id"] for row in val["extra_info"]}
    assert not train_ids & val_ids
    ids = [
        json.loads(line)
        for line in (ROOT / "data/splits/sciknoweval_monitor.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(set(ids)) == 32 and set(ids) <= val_ids
    val.index = [row["sample_id"] for row in val["extra_info"]]
    val = val.loc[ids].reset_index(drop=True)
    assert len(val) == 32 and val["ability"].value_counts().nunique() == 1
    train.to_parquet(BASE / "grpo_train_paper.parquet", index=False)
    val.to_parquet(BASE / "grpo_val32_paper.parquet", index=False)
    print(
        f"train={len(train)} validation={len(val)} by_domain={val['ability'].value_counts().to_dict()}"
    )


if __name__ == "__main__":
    main()
