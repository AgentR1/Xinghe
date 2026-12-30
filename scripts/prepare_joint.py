"""A train-only schedule matching the preserved experts' RL response counts.

This matches sampled responses, not group size, FLOPs, SFT, or optimizer recipe.
No generated answers are copied into the dataset: repeated rows are resampled
on-policy. The successful integration smoke is excluded from the formal budget.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from src.science_posttrain.opd_fusion import balanced_records

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/mixed_expert_budget_v1"
SKE, WORLD = "sciknoweval", "scienceworld/interactive"
BATCH, N, SEED = 32, 4, 20261028
EXPERTS = {
    SKE: {
        "segments": [
            {"updates": 101, "batch": 32, "n": 8},
            {"updates": 100, "batch": 32, "n": 8},
        ],
        "sft": "none in the RL lineage counted here",
    },
    WORLD: {
        "segments": [{"updates": 425, "batch": 8, "n": 4}],
        "sft": "SFT step 20 precedes the specialist only",
    },
}


def targets():
    return {
        domain: sum(s["updates"] * s["batch"] * s["n"] for s in info["segments"])
        for domain, info in EXPERTS.items()
    }


def minimum_quotas():
    result = targets()
    assert all(count % N == 0 for count in result.values())
    return {domain: count // N for domain, count in result.items()}


def quotas():
    """Round up a last static batch, distributing its 24 extra inputs fairly."""
    counts = minimum_quotas()
    total = sum(counts.values())
    padding = (-total) % BATCH
    extra_ske = round(padding * counts[SKE] / total)
    return {SKE: counts[SKE] + extra_ske, WORLD: counts[WORLD] + padding - extra_ske}


def composition():
    counts = quotas()
    assert sum(counts.values()) % BATCH == 0
    steps = sum(counts.values()) // BATCH
    return [
        {
            WORLD: (i * counts[WORLD]) // steps - ((i - 1) * counts[WORLD]) // steps,
            SKE: BATCH
            - ((i * counts[WORLD]) // steps - ((i - 1) * counts[WORLD]) // steps),
        }
        for i in range(1, steps + 1)
    ]


def identity(row):
    info = row["extra_info"]
    return (row["data_source"], str(info["sample_id"]))


def schedule(pools):
    rng = random.Random(SEED)
    streams, offsets = {}, Counter()
    for domain, count in quotas().items():
        streams[domain] = []
        assert len({identity(row) for row in pools[domain]}) == len(pools[domain])
        while len(streams[domain]) < count:
            cycle = list(pools[domain])
            rng.shuffle(cycle)
            streams[domain].extend(cycle)
        streams[domain] = streams[domain][:count]
    result = []
    for plan in composition():
        batch = []
        for domain in (SKE, WORLD):
            start = offsets[domain]
            used = set()
            # A seeded permutation can straddle epochs. Swap, never filter,
            # to keep repeated visits to one question in separate GRPO groups.
            for index in range(start, start + plan[domain]):
                if identity(streams[domain][index]) in used:
                    swap = next(
                        j
                        for j in range(index + 1, len(streams[domain]))
                        if identity(streams[domain][j]) not in used
                    )
                    streams[domain][index], streams[domain][swap] = (
                        streams[domain][swap],
                        streams[domain][index],
                    )
                used.add(identity(streams[domain][index]))
            batch.extend(streams[domain][start : start + plan[domain]])
            offsets[domain] += plan[domain]
        assert len(batch) == BATCH and len({identity(r) for r in batch}) == BATCH
        rng.shuffle(batch)
        result.extend(batch)
    assert dict(offsets) == quotas()
    return result


def audit_records(rows, monitor):
    assert len(rows) == sum(quotas().values())
    assert dict(Counter(r["data_source"] for r in rows)) == quotas()
    assert all(r["extra_info"]["split"] == "train" for r in rows)
    assert {identity(r) for r in rows}.isdisjoint({identity(r) for r in monitor})
    for start, plan in zip(range(0, len(rows), BATCH), composition(), strict=True):
        batch = rows[start : start + BATCH]
        assert dict(Counter(r["data_source"] for r in batch)) == plan
        assert len({identity(r) for r in batch}) == BATCH
    return {
        "prompt_visits": quotas(),
        "sampled_responses": {d: q * N for d, q in quotas().items()},
        "minimum_expert_responses": targets(),
        "round_up_extra_responses": {
            d: quotas()[d] * N - targets()[d] for d in targets()
        },
        "unique_inputs": dict(Counter(key[0] for key in {identity(r) for r in rows})),
        "steps": len(composition()),
        "tail_dropped": 0,
        "train_monitor_disjoint": True,
    }


def prepare(output):
    import pandas as pd

    ske_dir = ROOT / "data/processed/sciknoweval_l3_mcq_v2"
    world_dir = ROOT / "data/processed/scienceworld_easy_full"
    paths = {
        "ske_train": ske_dir / "rlvr_train.parquet",
        "ske_val": ske_dir / "rlvr_validation.parquet",
        "world_train": world_dir / "train.parquet",
        "world_dev": world_dir / "dev.parquet",
        "world_monitor": world_dir / "dev_monitor.parquet",
        "world_test": world_dir / "test.parquet",
    }
    data = {
        key: pd.read_parquet(path).to_dict("records") for key, path in paths.items()
    }
    assert len(data["ske_train"]) == 3234 and len(data["ske_val"]) == 404
    assert len(data["world_train"]) == 3592 and len(data["world_dev"]) == 1796

    def ske_key(row):
        return row["extra_info"]["sample_id"]

    train_ids = {ske_key(r) for r in data["ske_train"]}
    val_ids = {ske_key(r) for r in data["ske_val"]}
    heldout = {
        json.loads(line)["id"]
        for line in (ROOT / "eval/data/sciknoweval_l3_mcq_holdout.jsonl").open()
    }
    assert (
        len(heldout) == 405
        and train_ids.isdisjoint(val_ids | heldout)
        and val_ids.isdisjoint(heldout)
    )

    def world_key(row):
        info = row["extra_info"]
        return info["task"], int(info["variation"])

    worlds = {
        key: {world_key(r) for r in data[key]}
        for key in ("world_train", "world_dev", "world_test")
    }
    assert worlds["world_train"].isdisjoint(worlds["world_dev"] | worlds["world_test"])
    assert worlds["world_dev"].isdisjoint(worlds["world_test"])
    assert {world_key(r) for r in data["world_monitor"]} <= worlds["world_dev"]

    def convert(row, source, split):
        prompt = list(row["prompt"])
        truth = row["reward_model"]["ground_truth"]
        truth = (
            truth if isinstance(truth, str) else json.dumps(truth, ensure_ascii=False)
        )
        info = row["extra_info"]
        # Uniform Arrow schema; preserve original task metadata including split.
        return {
            "data_source": source,
            "agent_name": "ske_opd" if source == SKE else "world_opd",
            "prompt": prompt,
            "ability": row.get("ability", source),
            "reward_model": {
                "style": "rule" if source == SKE else "environment",
                "ground_truth": truth,
            },
            "extra_info": {
                "sample_id": str(info["sample_id"]),
                "task": str(info.get("task", "")),
                "variation": int(info.get("variation", -1)),
                "split": split,
                "subject": str(info.get("subject", "")),
            },
        }

    ske_train = [convert(r, SKE, "train") for r in data["ske_train"]]
    world_train = [convert(r, WORLD, "train") for r in data["world_train"]]
    ske_val = [convert(r, SKE, "validation") for r in data["ske_val"]]
    world_val = [convert(r, WORLD, "dev_monitor") for r in data["world_monitor"]]
    mixed = balanced_records(ske_train, world_train)
    # Periodic monitoring: same fixed SKE32 monitor IDs as prior training, plus
    # ScienceWorld's established 89 dev variations. No test feedback.
    old_monitor = pd.read_parquet(ske_dir / "grpo_val32_paper.parquet").to_dict(
        "records"
    )
    monitor_ids = {ske_key(r) for r in old_monitor}
    assert len(monitor_ids) == 32 and monitor_ids <= val_ids
    monitor = [
        r for r in ske_val if r["extra_info"]["sample_id"] in monitor_ids
    ] + world_val

    pools = {SKE: [], WORLD: []}
    seen = set()
    for row in mixed:
        if identity(row) not in seen:
            pools[row["data_source"]].append(row)
            seen.add(identity(row))
    rows = schedule(pools)
    report = audit_records(rows, monitor)
    assert len(monitor) == 121 and len(rows) == 509 * 32
    for samples, expected in [
        (rows, "047ef240694fcfe0cebb84fcd015dcf592874c3053e54201a5d5468e9aefc2e3"),
        (monitor, "624ccebc09acbfd6fac072d7c8b80e527acb20bdf3c29aa462b304cea723957a"),
    ]:
        assert (
            hashlib.sha256(
                "\n".join(identity(r)[1] for r in samples).encode()
            ).hexdigest()
            == expected
        )
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output / "train.parquet", index=False)
    pd.DataFrame(monitor).to_parquet(output / "monitor.parquet", index=False)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    prepare(DATA)
