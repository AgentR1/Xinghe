import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import merge_ties as ties


class TestTies(unittest.TestCase):
    def test_two_stages(self):
        import torch
        from safetensors.torch import load_file, save_file

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, ties.LOW_THREADS),
        ):

            def model(name, values):
                p = Path(d) / name
                p.mkdir()
                (p / "config.json").write_text("{}")
                (p / "tokenizer.json").write_text('{"model":{"vocab":{"a":0}}}')
                save_file(
                    {"param": torch.tensor(values, dtype=torch.bfloat16)},
                    p / "model.safetensors",
                )
                return p

            base = model("base", [0] * 10)
            left = model("left", [10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
            right = model("right", [-11, 5, 10, 9, 6, 5, 4, 3, 2, 1])
            joint = model("joint", [16, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            first = Path(d) / "first"
            final = Path(d) / "final"
            manifest = ties.merge(base, left, right, first, chunk=3)
            self.assertEqual(manifest["thresholds"], [8, 9])
            self.assertEqual(
                load_file(first / "model-ties-00001.safetensors")["param"].tolist(),
                [-11, 9, 9, 9, 0, 0, 0, 0, 0, 0],
            )
            ties.merge(base, first, joint, final, chunk=3)
            self.assertEqual(
                load_file(final / "model-ties-00001.safetensors")["param"].tolist(),
                [16, 9, 9, 9, 0, 0, 0, 0, 0, 0],
            )
