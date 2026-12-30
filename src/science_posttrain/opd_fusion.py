"""Small, dependency-light invariants for the joint GRPO experiment."""

import random

SKE = "sciknoweval"
WORLD = "scienceworld/interactive"
WORLD_METRICS = (
    "scienceworld_score",
    "scienceworld_success",
    "scienceworld_steps",
    "scienceworld_truncated",
    "scienceworld_context_exhausted",
    "scienceworld_loop_terminated",
    "scienceworld_no_progress_terminated",
    "scienceworld_invalid_actions",
    "scienceworld_rejected_actions",
    "scienceworld_assistant_tokens",
    "scienceworld_context_tokens_max",
    "scienceworld_valid_action_count_max",
    "scienceworld_shaped_reward",
)
SKE_METRICS = (
    "ske_correctness",
    "ske_format",
    "ske_generated_tokens",
    "ske_weighted_score",
)


def configure_worker_java():
    import shutil

    if not shutil.which("java"):
        raise RuntimeError("Java must be installed on every rollout worker")


def metric_schema(values):
    """veRL concatenates heterogeneous agent outputs using identical metric keys."""
    unexpected = set(values) - set(WORLD_METRICS + SKE_METRICS)
    if unexpected:
        raise ValueError(f"Unexpected OPD metrics: {unexpected}")
    return {key: float(values.get(key, 0.0)) for key in WORLD_METRICS + SKE_METRICS}


def balanced_records(ske, world, batch_size=8, seed=20261019):
    """Fixed pilot order, exactly half each domain in every batch, no dropped rows.

    Only training rows may be passed here. Oversample the smaller source, record
    the repetitions in the manifest, and never turn validation into training.
    """
    if batch_size < 2 or batch_size % 2 or not ske or not world:
        raise ValueError("Need two nonempty domains and an even batch size")
    half = batch_size // 2
    size = ((max(len(ske), len(world)) + half - 1) // half) * half
    rng = random.Random(seed)

    def expand(rows):
        result = []
        while len(result) < size:
            order = list(rows)
            rng.shuffle(order)
            result.extend(order[: size - len(result)])
        return result

    left, right = expand(ske), expand(world)
    result = []
    for start in range(0, size, half):
        group = left[start : start + half] + right[start : start + half]
        rng.shuffle(group)
        result.extend(group)
    return result


def validate_response_mask(output):
    if len(output.response_ids) != len(output.response_mask):
        raise ValueError("Response mask alignment broken")
    if not output.response_mask or not any(output.response_mask):
        raise ValueError("GRPO requires at least one student-generated token")
    if any(value not in (0, 1) for value in output.response_mask):
        raise ValueError("Response mask must only select generated assistant tokens")
