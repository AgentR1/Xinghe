"""Unfiltered official splits; fixed dev subset is monitoring, never the test."""

import hashlib
import json
import random
from collections import Counter

from prepare_scienceworld_rl import ROOT, SOURCE, convert, read_jsonl


def main():
    output = ROOT / "data/processed/scienceworld_easy_full"
    output.mkdir(parents=True, exist_ok=True)
    rows = {
        split: read_jsonl(SOURCE / f"scienceworld_{split}.jsonl")
        for split in ("train", "dev", "test")
    }
    keys = {}
    manifest = {"simplifications": "easy", "filter": "none", "splits": {}}
    for split, count in (("train", 3592), ("dev", 1796), ("test", 1819)):
        keys[split] = {(r["task"], int(r["variation"])) for r in rows[split]}
        assert len(rows[split]) == len(keys[split]) == count
        assert len({r["task"] for r in rows[split]}) == 30
        convert(rows[split], split).to_parquet(output / f"{split}.parquet", index=False)
        manifest["splits"][split] = {
            "rows": count,
            "task_types": 30,
            "source_sha256": hashlib.sha256(
                (SOURCE / f"scienceworld_{split}.jsonl").read_bytes()
            ).hexdigest(),
            "per_task": dict(sorted(Counter(r["task"] for r in rows[split]).items())),
        }
    assert keys["train"].isdisjoint(keys["dev"])
    assert keys["train"].isdisjoint(keys["test"])
    assert keys["dev"].isdisjoint(keys["test"])
    rng = random.Random(20261013)
    monitor = []
    for task in sorted({r["task"] for r in rows["dev"]}):
        group = sorted(
            (r for r in rows["dev"] if r["task"] == task),
            key=lambda r: int(r["variation"]),
        )
        monitor.extend(rng.sample(group, min(3, len(group))))
    convert(monitor, "dev_monitor").to_parquet(
        output / "dev_monitor.parquet", index=False
    )
    manifest["monitor"] = {
        "rows": len(monitor),
        "source": "official dev",
        "per_task_max": 3,
        "per_task": dict(sorted(Counter(r["task"] for r in monitor).items())),
        "seed": 20261013,
        "use": "periodic validation and checkpoint selection only",
    }
    manifest["protocol"] = {
        "max_model_len": 16384,
        "max_actions": 40,
        "max_action_tokens": 64,
        "eval_n": 1,
        "eval_temperature": 0,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {split: len(values) for split, values in rows.items()}
            | {"monitor": len(monitor)}
        )
    )


if __name__ == "__main__":
    main()
