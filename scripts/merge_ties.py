"""Exact global TIES on the SAME exported experts used by the linear baseline.

CPU FP32 arithmetic, BF16-aligned Base, global magnitude rank (not per-tensor
pruning), official mass sign election and disjoint mean. IEEE754 two-level
histograms obtain the exact global kth magnitude without materializing a 4B
coordinate flattened vector. Only trusted safetensors are read.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def catalog(root):
    files = sorted(root.glob("*.safetensors"))
    assert files, root
    entries = {}
    for path in files:
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < size < 100 * 1024**2
            header = json.loads(stream.read(size))
        for name, value in header.items():
            if name == "__metadata__":
                continue
            assert name not in entries, name
            entries[name] = {
                "file": path.name,
                "shape": value["shape"],
                "dtype": value["dtype"],
            }
    return entries


LOW_THREADS = {
    k: "1"
    for k in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ]
}
LOW_THREADS["TOKENIZERS_PARALLELISM"] = "false"


def kth_rank(n, density):
    assert n > 0 and 0 < density <= 1
    # Match the reference kthvalue convention, including its boundary tie.
    return 1 if density == 1 else max(1, n - int(n * density))


def magnitude_bits(values):
    import torch

    assert values.dtype == torch.float32
    return values.abs().contiguous().view(torch.int32).to(torch.int64)


def select_bin(hist, rank):
    import torch

    assert hist.dtype == torch.int64 and 1 <= rank <= int(hist.sum())
    index = int(
        torch.searchsorted(hist.cumsum(0), torch.tensor(rank, dtype=torch.int64))
    )
    return index, rank - int(hist[:index].sum())


def threshold_from_bins(high, low):
    return struct.unpack("<f", struct.pack("<I", (high << 16) | low))[0]


def trimmed(values, threshold):
    import torch

    return torch.where(values.abs() >= threshold, values, torch.zeros_like(values))


def disjoint_pair(left, right, global_sign):
    import torch

    elected = (left + right).sign()
    elected = torch.where(elected == 0, torch.full_like(elected, global_sign), elected)
    # The official fallback uses the negative branch when the whole-model
    # majority itself ties at zero. Preserve this edge case, do not improvise.
    keep_a = torch.where(elected > 0, left > 0, left < 0)
    keep_b = torch.where(elected > 0, right > 0, right < 0)
    counts = keep_a.to(torch.int32) + keep_b.to(torch.int32)
    return (left * keep_a + right * keep_b) / counts.clamp(min=1)


def file_meta(p):
    s = p.stat()
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "inode": s.st_ino}


def merge(
    base,
    left,
    right,
    output,
    density=0.2,
    scale=1.0,
    chunk=1024**2,
    shard_bytes=2 * 1024**3,
):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert all(os.environ.get(k) == v for k, v in LOW_THREADS.items())
    assert 0 < density <= 1 and scale > 0
    roots = [Path(x).resolve() for x in [base, left, right]]
    base, left, right = roots
    output = Path(output).resolve()
    assert output not in roots and not output.exists()
    working = output.with_name(output.name + ".building")
    assert not working.exists()
    configs = [json.loads((p / "config.json").read_text()) for p in roots]
    # Stock Qwen and veRL exports can have different wrapper metadata.
    for field in (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "rope_theta",
    ):
        values = [c.get("text_config", c).get(field) for c in configs]
        if len({v for v in values if v is not None}) > 1:
            raise ValueError(f"Incompatible {field}: {values}")

    def vocab(root):
        tok = json.loads((root / "tokenizer.json").read_text())
        return tok["model"]["vocab"], {
            x["id"]: x["content"] for x in tok.get("added_tokens", [])
        }

    assert vocab(left) == vocab(right) == vocab(base), "Token IDs differ"
    cats = [catalog(p) for p in roots]
    keys = sorted(cats[1])
    assert set(keys) == set(cats[2]) and set(keys) <= set(cats[0])
    for key in keys:
        assert cats[1][key]["shape"] == cats[2][key]["shape"] == cats[0][key]["shape"]
        assert cats[1][key]["dtype"] == cats[2][key]["dtype"]
        assert cats[1][key]["dtype"] in ["F32", "BF16", "F16"]
    before = {
        str(p): file_meta(p) for root in roots for p in root.glob("*.safetensors")
    }
    hashes = {p: sha256(Path(p)) for p in before}
    output.parent.mkdir(parents=True, exist_ok=True)
    assert (
        shutil.disk_usage(output.parent).free
        > sum(f.stat().st_size for f in left.glob("*.safetensors")) + 64 * 1024**2
    )
    working.mkdir()
    for p in left.iterdir():
        if p.is_file() and p.name in {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "processor_config.json",
            "merges.txt",
            "vocab.json",
            "added_tokens.json",
        }:
            shutil.copy2(p, working / p.name)
    with ExitStack() as stack:
        readers = [
            {
                f: stack.enter_context(
                    safe_open(str(root / f), framework="pt", device="cpu")
                )
                for f in {v["file"] for v in cat.values()}
            }
            for root, cat in zip(roots, cats)
        ]

        def chunks(key):
            tensors = [
                r[c[key]["file"]].get_tensor(key).reshape(-1)
                for r, c in zip(readers, cats)
            ]
            for start in range(0, tensors[1].numel(), chunk):
                end = min(start + chunk, tensors[1].numel())
                b = tensors[0][start:end].to(tensors[1].dtype).float()
                yield (
                    start,
                    end,
                    b,
                    tensors[1][start:end].float() - b,
                    tensors[2][start:end].float() - b,
                )

        high = [torch.zeros(65536, dtype=torch.int64) for _ in range(2)]
        n = 0
        nonzero = [0, 0]
        original_energy = [0.0, 0.0]
        for number, key in enumerate(keys, 1):
            for start, end, b, a, c in chunks(key):
                assert (
                    torch.isfinite(b).all()
                    and torch.isfinite(a).all()
                    and torch.isfinite(c).all()
                )
                n += end - start
                for i, d in enumerate([a, c]):
                    bits = magnitude_bits(d)
                    high[i] += torch.bincount(bits >> 16, minlength=65536)
                    nonzero[i] += int(torch.count_nonzero(d))
                    original_energy[i] += float(d.double().square().sum())
            if number % 100 == 0:
                print("global histogram", number, "/", len(keys), flush=True)
        rank = kth_rank(n, density)
        bins = [select_bin(h, rank) for h in high]
        low = [torch.zeros(65536, dtype=torch.int64) for _ in range(2)]
        for key in keys:
            for _, _, _, a, c in chunks(key):
                for i, d in enumerate([a, c]):
                    bits = magnitude_bits(d)
                    values = bits[(bits >> 16) == bins[i][0]] & 65535
                    low[i] += torch.bincount(values, minlength=65536)
        thresholds = [
            threshold_from_bins(bins[i][0], select_bin(low[i], bins[i][1])[0])
            for i in range(2)
        ]
        print(
            "global exact thresholds",
            thresholds,
            "rank",
            rank,
            "coordinates",
            n,
            flush=True,
        )
        retained = [0, 0]
        mask_counts = [0, 0]
        retained_energy = [0.0, 0.0]
        election_sum = 0
        cancel = 0
        conflicts = 0
        for key in keys:
            for _, _, _, a, c in chunks(key):
                values = [trimmed(a, thresholds[0]), trimmed(c, thresholds[1])]
                for i, d in enumerate(values):
                    retained[i] += int(torch.count_nonzero(d))
                    retained_energy[i] += float(d.double().square().sum())
                mask_counts[0] += int((a.abs() >= thresholds[0]).sum())
                mask_counts[1] += int((c.abs() >= thresholds[1]).sum())
                signs = (values[0] + values[1]).sign()
                election_sum += int((signs > 0).sum()) - int((signs < 0).sum())
                cancel += int(
                    ((signs == 0) & (values[0] != 0) & (values[1] != 0)).sum()
                )
                conflicts += int(
                    (
                        (values[0] != 0)
                        & (values[1] != 0)
                        & (values[0].sign() != values[1].sign())
                    ).sum()
                )
        global_sign = (election_sum > 0) - (election_sum < 0)
        print(
            "global sign fallback",
            global_sign,
            "election sum",
            election_sum,
            flush=True,
        )
        current = {}
        current_bytes = total = shards = 0
        index = {}
        samples = {}
        final_energy = 0.0

        def flush():
            nonlocal current, current_bytes, shards
            if not current:
                return
            shards += 1
            name = f"model-ties-{shards:05d}.safetensors"
            save_file(current, str(working / name), metadata={"format": "pt"})
            for k in current:
                index[k] = name
            print("saved", name, current_bytes, flush=True)
            current = {}
            current_bytes = 0

        for number, key in enumerate(keys, 1):
            original = readers[1][cats[1][key]["file"]].get_tensor(key)
            merged = torch.empty(original.shape, dtype=original.dtype, device="cpu")
            flat = merged.reshape(-1)
            for start, end, b, a, c in chunks(key):
                delta = disjoint_pair(
                    trimmed(a, thresholds[0]), trimmed(c, thresholds[1]), global_sign
                )
                value = b + scale * delta
                assert torch.isfinite(value).all()
                flat[start:end].copy_(value.to(original.dtype))
                final_energy += float(delta.double().square().sum())
            size = merged.numel() * merged.element_size()
            if current and current_bytes + size > shard_bytes:
                flush()
            current[key] = merged
            current_bytes += size
            total += size
            positions = sorted(
                {0, merged.numel() // 3, merged.numel() // 2, merged.numel() - 1}
            )
            samples[key] = (positions, flat[positions].clone())
            if number % 100 == 0:
                print("TIES tensors", number, "/", len(keys), flush=True)
        flush()
        assert set(catalog(working)) == set(keys)
        for filename in sorted(set(index.values())):
            with safe_open(str(working / filename), framework="pt", device="cpu") as f:
                for key in f.keys():
                    positions, expected = samples[key]
                    actual = f.get_tensor(key)
                    assert torch.equal(actual.reshape(-1)[positions], expected)
                    # Independent small-coordinate recomputation against inputs.
                    values = [
                        r[c[key]["file"]].get_tensor(key).reshape(-1)[positions]
                        for r, c in zip(readers, cats)
                    ]
                    b = values[0].to(values[1].dtype).float()
                    d = disjoint_pair(
                        trimmed(values[1].float() - b, thresholds[0]),
                        trimmed(values[2].float() - b, thresholds[1]),
                        global_sign,
                    )
                    assert torch.equal(expected, (b + scale * d).to(values[1].dtype)), (
                        key
                    )
    for p, meta in before.items():
        assert file_meta(Path(p)) == meta, "Source weights changed"
    (working / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2)
        + "\n"
    )
    state = {
        "completed": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "TIES: global top-k, mass sign, disjoint mean",
        "base": str(base),
        "left": str(left),
        "right": str(right),
        "density": density,
        "lambda": scale,
        "expert_weights": [1.0, 1.0],
        "base_precision": "Cast each Base tensor to the shared expert HF dtype before FP32 subtraction; same exported experts as linear baseline",
        "global_coordinates": n,
        "tensor_count": len(keys),
        "excluded_base_only_tensors": sorted(set(cats[0]) - set(keys)),
        "thresholds": thresholds,
        "kth_rank": rank,
        "boundary_policy": "Keep abs(delta)>=kth value, matching official implementation; tied boundaries can retain more than density",
        "input_nonzero_counts": nonzero,
        "retained_nonzero_counts": retained,
        "mask_counts": mask_counts,
        "retained_coordinate_fractions": [v / n for v in retained],
        "retained_energy_fractions": [
            e / o if o else 1.0 for e, o in zip(retained_energy, original_energy)
        ],
        "global_sign_fallback": global_sign,
        "global_elected_sign_sum": election_sum,
        "exact_sign_cancellations": cancel,
        "conflicting_trimmed_coordinates": conflicts,
        "pre_rounding_merged_delta_squared_norm": final_energy * scale**2,
        "output_weight_bytes": total,
        "output_shards": shards,
        "source_weight_sha256": hashes,
        "output_weight_sha256": {
            f: sha256(working / f) for f in sorted(set(index.values()))
        },
        "source_files_unmodified": True,
        "optimizer": "not merged",
        "npu_used": False,
        "source_code_sha256": sha256(Path(__file__)),
    }
    (working / "ties_manifest.json").write_text(json.dumps(state, indent=2) + "\n")
    working.rename(output)
    print(
        json.dumps(
            {
                "completed": True,
                "output": str(output),
                "retained_fractions": state["retained_coordinate_fractions"],
            },
            indent=2,
        ),
        flush=True,
    )
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "left", "right", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--density", type=float, default=0.2)
    p.add_argument("--scale", type=float, default=1.0)
    os.environ.update(LOW_THREADS)
    if not __debug__:
        raise RuntimeError("Run without -O to keep the integrity checks enabled")
    merge(**vars(p.parse_args()))
