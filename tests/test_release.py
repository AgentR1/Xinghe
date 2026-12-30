import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate
from rewards.science_reward import compute_score
from scripts.prepare_joint import composition, quotas
from src.science_posttrain import scienceworld_harness as sw

ROOT = Path(__file__).resolve().parents[1]


class Checks(unittest.TestCase):
    def test_release(self):
        archive = ROOT / "experiments/rl"
        with (archive / "release-test.csv").open() as f:
            (row,) = csv.DictReader(f)
        self.assertEqual(
            row["revision"],
            json.loads((ROOT / "models.lock.json").read_text())[
                "USTC-AGI/Xinghe-X1-4B"
            ],
        )
        self.assertAlmostEqual(float(row["ske_accuracy"]), 305 / 405)
        self.assertAlmostEqual(float(row["world_success"]), 1306 / 1819)
        self.assertEqual(round(float(row["world_raw_score"]), 2), 58.13)
        total = 0
        for file in ("grpo", "ppo", "cge-grpo", "joint", "scienceworld"):
            with (archive / (file + ".csv")).open() as f:
                steps = [
                    int(r["step"]) for r in csv.DictReader(f) if int(r["step"]) > 0
                ]
            self.assertEqual(steps, list(range(1, len(steps) + 1)))
            total += len(steps)
        self.assertEqual(total, 1562)

    def test_splits(self):
        groups = []
        for split, expected in [("train", 3592), ("dev", 1796), ("test", 1819)]:
            rows = (
                (ROOT / f"data/splits/scienceworld_{split}.jsonl")
                .read_text()
                .splitlines()
            )
            keys = {(r["task"], r["variation"]) for r in map(json.loads, rows)}
            self.assertEqual(len(keys), expected)
            self.assertEqual(len(rows), expected)
            for other in groups:
                self.assertFalse(keys & other)
            groups.append(keys)
        monitor, holdout = [
            set((ROOT / f"data/splits/sciknoweval_{s}.jsonl").read_text().splitlines())
            for s in ["monitor", "test"]
        ]
        self.assertEqual(
            (len(monitor), len(holdout), len(monitor & holdout)), (32, 405, 0)
        )

    def test_joint(self):
        plan = composition()
        self.assertEqual(len(plan), 509)
        self.assertTrue(all(sum(b.values()) == 32 for b in plan))
        self.assertEqual(
            quotas(), {"sciknoweval": 12883, "scienceworld/interactive": 3405}
        )

    def test_answer(self):
        self.assertIsNone(evaluate.extract_choice("A or B"))
        self.assertEqual(evaluate.extract_choice("Final Answer: c"), "C")
        self.assertEqual(
            evaluate.extract_choice("<answer>A</answer><answer>B</answer>"), "B"
        )
        for text, score in [("<answer>B</answer>", 1), ("<answer>A</answer>", 0.05)]:
            self.assertEqual(
                compute_score("sciknoweval", text, {"type": "choice", "answer": "B"}),
                score,
            )

    def test_world(self):
        with self.assertRaises(ValueError):
            sw.checked_action("take OBJ", {})
        with self.assertRaises(ValueError):
            sw.checked_action("look\ntake apple", {})
        with patch.object(evaluate, "science") as factory:
            env = factory.return_value
            env.reset.return_value = (
                "room",
                dict(taskDesc="task", inv="", look="room", score=0),
            )
            env.step.return_value = ("done", 100, True, {"score": 100})
            acts = iter(["take OBJ", "take apple"])
            row = evaluate.episode(
                dict(task="mock", variation=1), lambda msgs, cap: next(acts)
            )
            env.step.assert_called_once_with("take apple")
            self.assertEqual(
                (row["success"], row["score"], len(row["trace"])), (1, 100, 2)
            )
        summary = evaluate.summarize(
            "scienceworld", [row, dict(success=0, score=-100, termination="done")]
        )
        self.assertEqual((summary["success_rate"], summary["mean_raw_score"]), (0.5, 0))


if __name__ == "__main__":
    unittest.main()
