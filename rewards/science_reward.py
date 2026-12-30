"""Verifiable rewards for numeric, exact, multiple-choice, and symbolic science tasks."""

from __future__ import annotations

import json
import math
import re
from typing import Any

FINAL_RE = re.compile(r"(?:####|final(?: answer)?\s*[:：])\s*([^\n]+)", re.IGNORECASE)
ANSWER_TAG_RE = re.compile(r"<answer>\s*([^<\n]+?)\s*</answer>", re.IGNORECASE)
ANSWER_VALUE_RE = re.compile(
    r"(?:<answer>\s*|[\"']answer[\"']\s*:\s*[\"']?)([A-Z])",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
CHOICE_RE = re.compile(
    r"(?:####|final(?: answer)?\s*[:：])?\s*[\(\[]?([A-Z])[\)\]]?\s*$", re.IGNORECASE
)
_TOKENIZERS: dict[str, Any] = {}


def _ground_truth(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"type": "exact", "answer": str(value)}


def _final_text(solution: str) -> str:
    tagged = ANSWER_TAG_RE.findall(solution or "")
    if tagged:
        return tagged[-1].strip()
    answer_values = ANSWER_VALUE_RE.findall(solution or "")
    if answer_values:
        return answer_values[-1].strip()
    matches = FINAL_RE.findall(solution or "")
    return (
        matches[-1].strip()
        if matches
        else (solution or "").strip().splitlines()[-1].strip()
    )


def _numeric_score(prediction: str, spec: dict[str, Any]) -> float:
    numbers = NUMBER_RE.findall(prediction.replace(",", ""))
    if not numbers:
        return 0.0
    predicted = float(numbers[-1])
    expected = float(spec["answer"])
    absolute = float(spec.get("absolute_tolerance", 1e-6))
    relative = float(spec.get("relative_tolerance", 1e-4))
    return (
        1.0
        if math.isclose(predicted, expected, rel_tol=relative, abs_tol=absolute)
        else 0.0
    )


def _symbolic_score(prediction: str, spec: dict[str, Any]) -> float:
    def normalize_math_text(value: str) -> str:
        value = re.sub(r"\\(?:left|right)", "", value)
        value = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", value)
        value = value.replace("\\,", "").replace("\\!", "")
        value = re.sub(r"\\boxed\{(.*)\}", r"\1", value)
        return re.sub(r"[\s${}]", "", value).casefold()

    if normalize_math_text(prediction) == normalize_math_text(str(spec["answer"])):
        return 1.0
    try:
        from math_verify import parse, verify

        expected = parse(str(spec["answer"]))
        predicted = parse(prediction)
        if expected and predicted:
            return 1.0 if verify(expected, predicted) else 0.0
    except Exception:
        pass
    try:
        import sympy

        predicted = sympy.sympify(prediction.replace("^", "**"))
        expected = sympy.sympify(str(spec["answer"]).replace("^", "**"))
        return 1.0 if sympy.simplify(predicted - expected) == 0 else 0.0
    except Exception:
        return 0.0


def _correctness(solution_str: str, ground_truth: Any) -> float:
    spec = _ground_truth(ground_truth)
    prediction = _final_text(solution_str)
    reward_type = str(spec.get("type", "exact")).lower()
    if reward_type == "numeric":
        return _numeric_score(prediction, spec)
    if reward_type == "choice":
        match = CHOICE_RE.search(prediction)
        return float(
            bool(match) and match.group(1).upper() == str(spec["answer"]).upper()
        )
    if reward_type == "symbolic":
        return _symbolic_score(prediction, spec)
    return float(
        prediction.casefold().strip() == str(spec["answer"]).casefold().strip()
    )


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> float:
    if not (solution_str or "").strip():
        return 0.0
    correctness = _correctness(solution_str, ground_truth)
    format_reward = (
        0.05
        if (
            ANSWER_TAG_RE.search(solution_str or "")
            or FINAL_RE.search(solution_str or "")
        )
        else 0.0
    )
    return min(1.0, 0.95 * correctness + format_reward)
