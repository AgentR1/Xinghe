"""Task-reward RL adapters, isolated from the frozen OPD/evaluation adapters."""

import hashlib
import json
import math
import os
from functools import wraps
from pathlib import Path

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

from science_posttrain.opd_fusion import (
    SKE,
    WORLD,
    configure_worker_java,
    metric_schema,
    validate_response_mask,
)
from science_posttrain.scienceworld_agent_loop import ScienceWorldAgentLoop
from science_posttrain.scienceworld_harness import (
    CANONICAL_EVAL_HARNESS_VERSION,
    canonical_action_tokenizer,
)


def audit_directory():
    directory = Path(os.environ["FUSION_RL_AUDIT_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def fail_closed(function):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        try:
            return await function(*args, **kwargs)
        except Exception as error:
            (audit_directory() / f"fatal-{os.getpid()}.json").write_text(
                json.dumps(
                    {
                        "error_type": type(error).__name__,
                        "policy": "abort; never drop failed domain",
                    }
                )
                + "\n"
            )
            raise

    return wrapped


def require_rl(loop):
    if loop.config.distillation.enabled:
        raise ValueError("Task-reward RL must not start any distillation teacher")
    if (
        loop.config.algorithm.adv_estimator != "grpo"
        or loop.config.actor_rollout_ref.rollout.n != 4
    ):
        raise ValueError(
            "This experiment requires GRPO with four trajectories per prompt"
        )
    if loop.apply_chat_template_kwargs.get("enable_thinking") is not False:
        raise ValueError("Keep the matched nonthinking protocol")


def audit_output(output, domain, kwargs, harness):
    validate_response_mask(output)
    reward = float(output.reward_score)
    if not math.isfinite(reward):
        raise ValueError("Non-finite task reward")
    info = kwargs["extra_info"]
    if info["split"] not in ("train", "validation", "dev_monitor"):
        raise ValueError("Forbidden input split")
    record = {
        "domain": domain,
        "sample_id": str(info["sample_id"]),
        "split": info["split"],
        "step": int(kwargs.get("global_steps", -1)),
        "reward": reward,
        "assistant_tokens": sum(output.response_mask),
        "trajectory_tokens": len(output.response_ids),
        "observation_tokens": len(output.response_mask) - sum(output.response_mask),
        "mask_valid": True,
        "harness": harness,
        "response_sha256": hashlib.sha256(
            json.dumps(output.response_ids).encode()
        ).hexdigest(),
    }
    with (audit_directory() / f"trajectories-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")


class SciKnowFusionRLAgentLoop(SingleTurnAgentLoop):
    def __init__(self, *args, max_answer_tokens=8192, **kwargs):
        super().__init__(*args, **kwargs)
        require_rl(self)
        self.max_answer_tokens = int(max_answer_tokens)

    @fail_closed
    async def run(self, sampling_params, **kwargs):
        from rewards.science_reward import (
            ANSWER_TAG_RE,
            FINAL_RE,
            _correctness,
            compute_score,
        )

        sampling_params = dict(sampling_params)
        sampling_params["max_tokens"] = min(
            self.max_answer_tokens, self.response_length
        )
        output = await super().run(sampling_params, **kwargs)
        text = self.tokenizer.decode(output.response_ids, skip_special_tokens=True)
        truth = kwargs["reward_model"]["ground_truth"]
        correct = _correctness(text, truth) if text.strip() else 0.0
        # Unchanged task reward: .95 correctness + .05 format, no token reward.
        output.reward_score = compute_score(SKE, text, truth) if text.strip() else 0.0
        output.extra_fields["reward_extra_info"] = metric_schema(
            {
                "ske_correctness": correct,
                "ske_format": float(
                    bool(ANSWER_TAG_RE.search(text) or FINAL_RE.search(text))
                ),
                "ske_generated_tokens": sum(output.response_mask),
                "ske_weighted_score": output.reward_score,
            }
        )
        audit_output(output, SKE, kwargs, "matched-single-turn-nonthinking-8192")
        return output


class ScienceWorldFusionRLAgentLoop(ScienceWorldAgentLoop):
    def __init__(self, *args, **kwargs):
        if kwargs.pop("canonical_eval", False):
            raise ValueError(
                "Use the explicit RL adapter, not an evaluation-only bypass"
            )
        super().__init__(*args, canonical_eval=False, **kwargs)
        require_rl(self)
        self.continuous_token_builder = create_continuous_token_builder(
            canonical_action_tokenizer(self.tokenizer),
            model_family="qwen35",
            model_path=self.config.actor_rollout_ref.model.path,
            chat_template_kwargs=self.apply_chat_template_kwargs,
        )
        self.harness_version = CANONICAL_EVAL_HARNESS_VERSION

    @fail_closed
    async def run(self, sampling_params, **kwargs):
        configure_worker_java()
        output = await super().run(sampling_params, **kwargs)
        # Preserve the established completion-first environment reward, including
        # its historical successful-action-count bonus; NO new token incentive.
        output.extra_fields["reward_extra_info"] = metric_schema(
            output.extra_fields["reward_extra_info"]
        )
        audit_output(output, WORLD, kwargs, self.harness_version)
        return output
