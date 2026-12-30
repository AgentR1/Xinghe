"""veRL agent loop for online reinforcement learning in ScienceWorld."""

from __future__ import annotations

import asyncio
import atexit
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
)
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

from science_posttrain.scienceworld_harness import (
    CANONICAL_EVAL_HARNESS_VERSION,
    HARNESS_VERSION,
    SYSTEM_PROMPT,
    action_tokenizer,
    canonical_action_tokenizer,
    checked_action,
    close_action_turn,
    initial_state_prompt,
    next_state_prompt,
    refresh_state,
)

_ENV = None
_ENV_STEP_LIMIT: int | None = None
_ENV_LOCK: asyncio.Lock | None = None


def shaped_environment_reward(
    score: int | float,
    *,
    success: bool,
    steps: int,
    max_steps: int,
    loop_terminated: bool = False,
    partial_scale: float = 0.2,
    incomplete_penalty: float = 0.1,
    repetition_penalty: float = 0.1,
    success_efficiency_bonus: float = 0.1,
) -> float:
    """Reward completion first while retaining a small partial-progress signal.

    Every successful trajectory scores at least 1.0. An incomplete trajectory can
    never approach that value, so avoiding a terminal failure or farming partial
    score cannot dominate task completion.
    """
    score = float(score)
    if success:
        efficiency = max(0.0, 1.0 - float(steps) / max(1, max_steps))
        return 1.0 + success_efficiency_bonus * efficiency
    if score < 0:
        return -1.0
    progress = partial_scale * min(score, 99.0) / 100.0
    reward = progress - incomplete_penalty * (1.0 - min(score, 99.0) / 100.0)
    if loop_terminated:
        reward -= repetition_penalty
    return max(-0.5, min(partial_scale, reward))


def is_invalid_observation(observation: str) -> bool:
    value = observation.casefold()
    markers = (
        "no known action matches",
        "i don't understand",
        "you can't",
        "cannot do that",
        "not a valid action",
    )
    return any(marker in value for marker in markers)


def _close_environment() -> None:
    global _ENV
    if _ENV is not None:
        try:
            _ENV.close()
        except Exception:
            pass
        _ENV = None


atexit.register(_close_environment)


def _environment(step_limit: int):
    global _ENV, _ENV_STEP_LIMIT
    if _ENV is None or _ENV_STEP_LIMIT != step_limit:
        _close_environment()
        from scienceworld import ScienceWorldEnv

        _ENV = ScienceWorldEnv(envStepLimit=step_limit)
        _ENV_STEP_LIMIT = step_limit
    return _ENV


def _environment_lock() -> asyncio.Lock:
    global _ENV_LOCK
    if _ENV_LOCK is None:
        _ENV_LOCK = asyncio.Lock()
    return _ENV_LOCK


class ScienceWorldAgentLoop(AgentLoopBase):
    """Run one complete environment episode and return its token trajectory."""

    def __init__(
        self,
        *args,
        max_steps: int = 80,
        max_action_tokens: int = 64,
        loop_patience: int = 5,
        no_progress_patience: int = 20,
        partial_scale: float = 0.2,
        incomplete_penalty: float = 0.1,
        repetition_penalty: float = 0.1,
        success_efficiency_bonus: float = 0.1,
        trace_dir: str | None = None,
        simplifications: str = "",
        canonical_eval: bool = False,
        action_template: str = "qwen35",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # ScienceWorld is text-only even when the Qwen model has a vision processor.
        # Use model-aware boundary handling rather than legacy processor stitching.
        if canonical_eval:
            if self.config.trainer.get("val_only", False) is not True:
                raise ValueError(
                    "Canonical-prefix adapter is evaluation-only; training behavior must not change"
                )
            if self.apply_chat_template_kwargs.get("enable_thinking") is not False:
                raise ValueError("Canonical evaluation requires enable_thinking=false")
        self.harness_version = (
            CANONICAL_EVAL_HARNESS_VERSION if canonical_eval else HARNESS_VERSION
        )
        if action_template == "qwen35":
            adapted_tokenizer = (
                canonical_action_tokenizer(self.tokenizer)
                if canonical_eval
                else action_tokenizer(self.tokenizer)
            )
            self.continuous_token_builder = create_continuous_token_builder(
                adapted_tokenizer,
                model_family="qwen35",
                model_path=self.config.actor_rollout_ref.model.path,
                chat_template_kwargs=self.apply_chat_template_kwargs,
            )
            self.action_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        else:
            raise ValueError(f"Unknown ScienceWorld action template: {action_template}")
        self.enable_continuous_token = True
        self.turn_separator = []
        self.max_steps = int(max_steps)
        self.max_action_tokens = int(max_action_tokens)
        self.loop_patience = int(loop_patience)
        self.no_progress_patience = int(no_progress_patience)
        self.partial_scale = float(partial_scale)
        self.incomplete_penalty = float(incomplete_penalty)
        self.repetition_penalty = float(repetition_penalty)
        self.success_efficiency_bonus = float(success_efficiency_bonus)
        self.response_length = int(self.rollout_config.response_length)
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.simplifications = str(simplifications)

    def _cap_text_prompt_length(self, prompt_ids: list[int]) -> list[int]:
        if len(prompt_ids) > int(self.rollout_config.prompt_length):
            raise ValueError(
                f"ScienceWorld initial state needs {len(prompt_ids)} tokens; "
                "increase MAX_PROMPT_LENGTH. Refusing to truncate task/actions."
            )
        return prompt_ids

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info", {}) or {}
        task = str(extra_info["task"])
        variation = int(extra_info["variation"])
        request_id = uuid4().hex

        async with _environment_lock():
            env = _environment(self.max_steps)
            env.load(task, variation, self.simplifications)
            simplifications_used = env.get_simplifications_used()
            observation, info = env.reset()
            info = refresh_state(env, observation, info)

            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": initial_state_prompt(env, observation, info),
                },
            ]

            if self.enable_continuous_token:
                runtime_ids = await self.ct_build_initial_tokens(messages)
            else:
                runtime_ids = await self.apply_chat_template(messages)
            response_mask: list[int] = []
            response_logprobs: list[float] | None = (
                [] if self.rollout_config.calculate_log_probs else None
            )
            actions: list[str] = []
            trace: list[dict[str, Any]] = []
            rollout_extra_fields: dict[str, Any] = {}
            generation_seconds = 0.0
            truncated = False
            context_exhausted = False
            loop_terminated = False
            no_progress_terminated = False
            invalid_actions = 0
            rejected_actions = 0
            assistant_tokens = 0
            valid_action_count_max = len(info.get("valid", []))
            context_tokens_max = len(runtime_ids)
            state_action_counts: Counter[tuple[str, str]] = Counter()
            no_progress_steps = 0
            previous_score = float(info.get("score", 0))

            for _ in range(self.max_steps):
                # Never generate beyond the configured prompt + trajectory budget.
                remaining = self.response_length - len(response_mask)
                if remaining <= 0:
                    truncated = True
                    context_exhausted = True
                    break
                turn_sampling = dict(sampling_params)
                turn_sampling["max_tokens"] = min(self.max_action_tokens, remaining)
                # A ScienceWorld action is one line. Stop generation at the
                # delimiter rather than generating and discarding many commands.
                turn_sampling["stop"] = ["\n", "\r"]
                turn_sampling["include_stop_str_in_output"] = False
                started = time.perf_counter()
                generated = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=runtime_ids,
                    sampling_params=turn_sampling,
                )
                generation_seconds += time.perf_counter() - started
                context_tokens_max = max(
                    context_tokens_max, len(runtime_ids) + len(generated.token_ids)
                )
                if not rollout_extra_fields:
                    rollout_extra_fields.update(generated.extra_fields)
                else:
                    max_global_steps = generated.extra_fields.get("max_global_steps")
                    if max_global_steps is not None:
                        rollout_extra_fields["max_global_steps"] = max_global_steps

                if self.enable_continuous_token:
                    (
                        merged,
                        response_mask,
                        merged_logprobs,
                    ) = await self.ct_merge_assistant_token(
                        runtime_ids,
                        generated.token_ids,
                        response_mask,
                        response_logprobs,
                        assistant_logprobs=generated.log_probs,
                    )
                    runtime_ids = merged.token_ids
                    response_logprobs = merged_logprobs
                else:
                    runtime_ids += generated.token_ids
                    response_mask += [1] * len(generated.token_ids)
                    if response_logprobs is not None:
                        response_logprobs += generated.log_probs or [0.0] * len(
                            generated.token_ids
                        )

                assistant_text = self.tokenizer.decode(
                    generated.token_ids, skip_special_tokens=True
                )
                runtime_ids, response_mask, response_logprobs = close_action_turn(
                    runtime_ids,
                    response_mask,
                    response_logprobs,
                    self.action_end_id,
                )
                assistant_tokens += len(generated.token_ids)
                try:
                    action = checked_action(assistant_text, info)
                    action_error = ""
                except ValueError as exc:
                    action = assistant_text.strip()
                    action_error = str(exc)
                actions.append(action)
                state_prompt = messages[-1]["content"]
                messages.append({"role": "assistant", "content": assistant_text})
                if action_error:
                    rejected_actions += 1
                    observation = f"Invalid action (not executed): {action_error}"
                    score_delta, done = 0, False
                else:
                    observation, score_delta, done, info = env.step(action)
                    invalid_actions += int(is_invalid_observation(observation))
                if not done:
                    info = refresh_state(env, observation, info)
                    valid_action_count_max = max(
                        valid_action_count_max, len(info.get("valid", []))
                    )
                current_score = float(info.get("score", previous_score + score_delta))
                if self.trace_dir is not None:
                    trace.append(
                        {
                            "state_prompt": state_prompt,
                            "response": assistant_text,
                            "action": action,
                            "rejected": bool(action_error),
                            "result": observation,
                            "score": current_score,
                            "generated_tokens": len(generated.token_ids),
                        }
                    )
                state_action = (
                    action.casefold().strip(),
                    observation.casefold().strip(),
                )
                state_action_counts[state_action] += 1
                if current_score > previous_score:
                    no_progress_steps = 0
                    state_action_counts.clear()
                else:
                    no_progress_steps += 1
                previous_score = current_score

                if done or len(response_mask) >= self.response_length:
                    truncated = not done and len(response_mask) >= self.response_length
                    context_exhausted = truncated
                    break
                if state_action_counts[state_action] >= self.loop_patience:
                    loop_terminated = True
                    break
                if (
                    self.no_progress_patience > 0
                    and no_progress_steps >= self.no_progress_patience
                ):
                    no_progress_terminated = True
                    break

                previous_messages = list(messages)
                messages.append(
                    {
                        "role": "user",
                        "content": next_state_prompt(
                            observation,
                            info,
                            previous_action=action,
                            score_delta=score_delta,
                            recent_actions=actions,
                        ),
                    }
                )
                if self.enable_continuous_token:
                    (
                        merged,
                        response_mask,
                        merged_logprobs,
                    ) = await self.ct_merge_non_assistant_msg(
                        previous_messages,
                        messages,
                        runtime_ids,
                        response_mask,
                        response_logprobs,
                    )
                    runtime_ids = merged.token_ids
                    response_logprobs = merged_logprobs
                else:
                    observation_ids = await self.apply_chat_template(
                        [messages[-1]], remove_system_prompt=True
                    )
                    observation_ids = self.turn_separator + observation_ids
                    runtime_ids += observation_ids
                    response_mask += [0] * len(observation_ids)
                    if response_logprobs is not None:
                        response_logprobs += [0.0] * len(observation_ids)

                context_tokens_max = max(context_tokens_max, len(runtime_ids))
                if len(response_mask) >= self.response_length:
                    truncated = True
                    context_exhausted = True
                    break
            else:
                truncated = True

            score = int(info.get("score", 0))
            success = score >= 100
            shaped_reward = shaped_environment_reward(
                score,
                success=success,
                steps=len(actions),
                max_steps=self.max_steps,
                loop_terminated=loop_terminated or no_progress_terminated,
                partial_scale=self.partial_scale,
                incomplete_penalty=self.incomplete_penalty,
                repetition_penalty=self.repetition_penalty,
                success_efficiency_bonus=self.success_efficiency_bonus,
            )
            response_ids = runtime_ids[-len(response_mask) :] if response_mask else []
            prompt_ids = (
                runtime_ids[: len(runtime_ids) - len(response_mask)]
                if response_mask
                else runtime_ids
            )
            response_ids = response_ids[: self.response_length]
            response_mask = response_mask[: self.response_length]
            if response_logprobs is not None:
                response_logprobs = response_logprobs[: self.response_length]

            reward_info = {
                "scienceworld_score": float(score),
                "scienceworld_success": float(success),
                "scienceworld_steps": float(len(actions)),
                "scienceworld_truncated": float(truncated),
                "scienceworld_context_exhausted": float(context_exhausted),
                "scienceworld_loop_terminated": float(loop_terminated),
                "scienceworld_no_progress_terminated": float(no_progress_terminated),
                "scienceworld_invalid_actions": float(invalid_actions),
                "scienceworld_rejected_actions": float(rejected_actions),
                "scienceworld_assistant_tokens": float(assistant_tokens),
                "scienceworld_context_tokens_max": float(context_tokens_max),
                "scienceworld_valid_action_count_max": float(valid_action_count_max),
                "scienceworld_shaped_reward": float(shaped_reward),
            }
            global_steps = int(kwargs.get("global_steps", 0))
            rollout_extra_fields.setdefault("min_global_steps", global_steps)
            rollout_extra_fields.setdefault("max_global_steps", global_steps)
            rollout_extra_fields["reward_extra_info"] = reward_info
            rollout_extra_fields["scienceworld_harness_version"] = self.harness_version
            if self.trace_dir is not None:
                self.trace_dir.mkdir(parents=True, exist_ok=True)
                (self.trace_dir / f"{request_id}.json").write_text(
                    json.dumps(
                        {
                            "harness_version": self.harness_version,
                            "task": task,
                            "variation": variation,
                            "simplifications_requested": self.simplifications,
                            "simplifications_used": simplifications_used,
                            "global_steps": global_steps,
                            "metrics": reward_info,
                            "turns": trace,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=response_mask,
                response_logprobs=response_logprobs,
                reward_score=shaped_reward,
                num_turns=2 * len(actions) + 1,
                metrics=AgentLoopMetrics(generate_sequences=generation_seconds),
                extra_fields=rollout_extra_fields,
            )
