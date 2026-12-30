"""Exercise the user-facing commands without an accelerator or a network."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import train
from scripts import prepare_joint_base as joint

ROOT = Path(__file__).resolve().parents[1]


class Training(unittest.TestCase):
    def cli(self, *args, root=ROOT, success=True):
        p = subprocess.run(
            [sys.executable, str(root / "train.py"), *args],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
        return p.stdout if success else p.stderr

    def test_release_plan(self):
        plan = self.cli("run", "--dry-run")
        for stage in ("grpo", "cge", "sft", "world", "joint"):
            self.assertIn(
                f"--local_dir {train.checkpoint(stage)} --target_dir {train.exported(stage)}",
                plan,
            )
        self.assertIn("global_step_20/merged_hf", plan)
        self.assertNotIn("global_step_20/actor", plan)
        self.assertIn("prepare_scienceworld_gold_sft.py --release", plan)
        self.assertEqual(plan.count("scripts/merge_ties.py"), 2)
        self.assertEqual(plan.count("--base models/Qwen3.5-4B-joint-base"), 2)
        self.assertLess(
            plan.index("prepare_joint_base"), plan.index("grpo_v2.sh joint")
        )
        self.assertIn(
            "--right checkpoints/joint-grpo/global_step_509/actor/merged_hf", plan
        )

    def test_shortcut_and_boundaries(self):
        plan = self.cli("run", "--use-experts", "--dry-run")
        self.assertEqual(plan.count("verl.model_merger"), 1)
        self.assertNotIn("gold_sft", plan)
        self.assertIn("grpo_v2.sh joint", plan)
        for repo in train.REPOS:
            self.assertIn(repo, plan)
        limited = self.cli(
            "run", "--dry-run", "--start-at", "cge", "--stop-after", "cge"
        )
        self.assertEqual(limited.count("verl.model_merger"), 1)
        self.assertNotIn("download.py", limited)
        self.cli(
            "run", "--dry-run", "--use-experts", "--start-at", "sft", success=False
        )
        self.cli(
            "run",
            "--dry-run",
            "--start-at",
            "joint",
            "--stop-after",
            "sft",
            success=False,
        )

    def test_release_hashes(self):
        reference = json.loads((ROOT / "data/merge-reference.json").read_text())
        evaluation = json.loads((ROOT / "data/evaluation.json").read_text())
        self.assertEqual(reference["final"], evaluation["model_weight_sha256"])
        self.assertEqual(len(reference["final"]), 5)

    def test_rebuild_plan(self):
        plan = self.cli("rebuild", "--dry-run")
        pins = json.loads((ROOT / "models.lock.json").read_text())
        for repo in ("Qwen/Qwen3.5-4B", *train.REPOS, train.JOINT_REPO):
            self.assertRegex(pins[repo], r"^[0-9a-f]{40}$")
            self.assertIn(f"scripts/download.py {repo}\n", plan)
        self.assertNotIn("USTC-AGI/Xinghe-X1-4B", plan)
        self.assertNotIn("verl.", plan)
        self.assertEqual(plan.count("scripts/merge_ties.py"), 2)
        self.assertIn("--right models/" + train.JOINT_REPO.split("/")[-1], plan)
        self.assertTrue(plan.strip().endswith("--verify-rebuild models/xinghe-rebuilt"))

    def test_sft_pools(self):
        archive = ROOT / "data/splits"
        manifest = json.loads((archive / "scienceworld_sft.json").read_text())
        for split, fold, size in [("train", "train", 187), ("validation", "dev", 25)]:
            pool = {
                f"scienceworld-gold-{fold}-{r['task']}-{r['variation']}"
                for r in map(
                    json.loads,
                    (archive / f"scienceworld_{fold}.jsonl").read_text().splitlines(),
                )
            }
            ids = manifest[split]["ids"]
            self.assertEqual(len(ids), size)
            self.assertEqual(len(set(ids)), size)
            self.assertLessEqual(set(ids), pool)

    def test_real_cpu_pipeline_on_toy_weights(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            for script in (
                "train.py",
                "scripts/prepare_joint_base.py",
                "scripts/merge_ties.py",
            ):
                shutil.copy(ROOT / script, root / script)
            base = root / train.BASE
            left, right = [root / p for p in train.specialists(True)]
            policy = root / "custom joint"
            for path, vals in [
                (base, [0] * 10),
                (left, list(range(10, 0, -1))),
                (right, [-11, 5, 10, 9, 6, 5, 4, 3, 2, 1]),
                (policy, [16] + [0] * 9),
            ]:
                path.mkdir(parents=True)
                for name in joint.METADATA:
                    (path / name).write_text("{}")
                config = dict.fromkeys(
                    (
                        "hidden_size",
                        "num_hidden_layers",
                        "num_attention_heads",
                        "num_key_value_heads",
                        "intermediate_size",
                        "vocab_size",
                        "head_dim",
                    ),
                    1,
                )
                config["mtp_num_hidden_layers"] = int(path == base)
                (path / "config.json").write_text(json.dumps({"text_config": config}))
                tokens = (
                    []
                    if path == base
                    else [{"id": k, "content": v} for k, v in joint.EXTRA.items()]
                )
                (path / "tokenizer.json").write_text(
                    json.dumps({"model": {"vocab": {"a": 0}}, "added_tokens": tokens})
                )
                save_file(
                    {"param": torch.tensor(vals, dtype=torch.bfloat16)},
                    path / "model.safetensors",
                )
            (base / joint.INDEX).write_text(
                json.dumps({"weight_map": {"param": "model.safetensors"}})
            )
            self.cli("merge", "--use-experts", "--joint", str(policy), root=root)
            view = root / train.JOINT_BASE
            self.assertTrue(
                os.path.samefile(base / "model.safetensors", view / "model.safetensors")
            )
            self.assertEqual(
                (view / "config.json").read_bytes(), (left / "config.json").read_bytes()
            )
            joint.prepare(base, left, view)
            actual = load_file(root / train.FINAL / "model-ties-00001.safetensors")
            self.assertEqual(actual["param"].tolist(), [16, 9, 9, 9, 0, 0, 0, 0, 0, 0])
            self.assertIn(
                "exists",
                self.cli(
                    "merge",
                    "--use-experts",
                    "--joint",
                    str(policy),
                    root=root,
                    success=False,
                ),
            )
            # Exercise the public route using an offline miniature Hub snapshot.
            name = "model-ties-00001.safetensors"
            expected = hashlib.sha256(
                (root / train.FINAL / name).read_bytes()
            ).hexdigest()
            shutil.rmtree(root / train.FIRST)
            shutil.rmtree(root / train.FINAL)
            policy.rename(root / "models" / train.JOINT_REPO.split("/")[-1])
            (root / "data").mkdir()
            (root / "data/evaluation.json").write_text(
                json.dumps({"model_weight_sha256": {name: expected}})
            )
            shutil.copy(ROOT / "models.lock.json", root)
            shutil.copy(ROOT / "scripts/download.py", root / "scripts")
            (root / "scripts/huggingface_hub.py").write_text(
                "def snapshot_download(repo_id, revision, local_dir, allow_patterns):\n"
                "    assert local_dir.name == repo_id.split('/')[-1]\n"
                "    assert len(revision) == 40 and local_dir.exists()\n"
            )
            self.assertIn("Verified " + name, self.cli("rebuild", root=root))
            (left / "chat_template.jinja").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "Chat templates"):
                joint.validate(base, left)
