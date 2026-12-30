"""Single-rollout evaluation using a local vLLM completions server."""

import argparse
import atexit
import functools
import hashlib
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path

from src.science_posttrain import scienceworld_harness as sw

ROOT = Path(__file__).resolve().parent


def extract_choice(text):
    matches = re.findall(r"<answer>\s*([A-D])\s*</answer>", text, re.I) or re.findall(
        r"final(?: answer)?\s*[:：]\s*([A-D])", text, re.I
    )
    return matches[-1].upper() if matches else None


def generate(args, ids, limit, task):
    body = dict(
        model=args.model, prompt=ids, max_tokens=limit, temperature=0.0, top_p=1.0
    )
    if task == "sciknoweval":
        body.update(temperature=0.6, top_p=0.95)
    if task == "scienceworld":
        body["stop"] = ["\n", "\r"]
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    req = urllib.request.Request(
        args.url.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as f:
        reply = json.load(f)
    choice = reply["choices"][0]
    if choice.get("finish_reason") not in {"stop", "length"}:
        raise RuntimeError("Unexpected completion termination")
    return choice["text"]


@functools.lru_cache(maxsize=1)
def science():
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv(envStepLimit=40)
    atexit.register(science.cache_clear)  # ScienceWorld 1.2.3 closes on destruction.
    return env


def episode(row, ask):
    steps = 40
    env = science()
    env.load(row["task"], row["variation"], "easy")
    obs, info = env.reset()
    info = sw.refresh_state(env, obs, info)
    prompt = sw.initial_state_prompt(env, obs, info)
    score = float(info.get("score", 0))
    messages = [dict(role="system", content=sw.SYSTEM_PROMPT)]
    trace = []
    actions = []
    repeats = Counter()
    stalled = 0
    success = False
    reason = "steps"
    for _ in range(steps):
        messages.append(dict(role="user", content=prompt))
        text = ask(messages, 64)
        if text is None:
            reason = "context"
            break
        messages.append(dict(role="assistant", content=text))
        try:
            action = sw.checked_action(text, info)
        except ValueError as exc:
            action = text.strip()
            obs = f"Invalid action (not executed): {exc}"
            delta, done = 0, False
        else:
            obs, delta, done, info = env.step(action)
        actions.append(action)
        if not done:
            info = sw.refresh_state(env, obs, info)
        current = float(info.get("score", score + delta))
        key = (action.casefold().strip(), obs.casefold().strip())
        repeats[key] += 1
        if current > score:
            stalled = 0
            repeats.clear()
        else:
            stalled += 1
        score = current
        success = score >= 100
        if not done:
            prompt = sw.next_state_prompt(
                obs,
                info,
                previous_action=action,
                score_delta=delta,
                recent_actions=actions,
            )
        trace.append(dict(action=action, score=score, observation=obs))
        if done:
            reason = "done"
            break
        if repeats[key] >= 4 or stalled >= 20:
            reason = "loop" if repeats[key] >= 4 else "no_progress"
            break
    return dict(
        success=int(success),
        score=score,
        trace=trace,
        termination=reason,
        split=row.get("split"),
    )


@functools.lru_cache(maxsize=2)
def tokenizer(path, task):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return sw.canonical_action_tokenizer(tok) if task == "scienceworld" else tok


def evaluate(args, task, row):
    qa = task == "sciknoweval"
    tok = tokenizer(args.tokenizer, task)
    first = None

    def ask(messages, cap):
        nonlocal first
        ids = tok.apply_chat_template(
            messages,
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        if first is None:
            first = len(ids)
        if qa:
            if first > 8192:
                raise ValueError("QA prompt overflow")
        else:
            if first > 2048:
                raise ValueError("Agent prompt overflow")
            remaining = 14336 - (len(ids) - first)
            cap = min(cap, remaining)
            if cap < 1:
                return None
        return generate(args, ids, cap, task)

    if qa:
        text = ask([dict(role="user", content=row["prompt"])], 8192)
        answer = extract_choice(text)
        return dict(
            id=row["id"],
            answer=answer,
            correct=int(answer == row["ground_truth"]["answer"]),
            response=text,
        )
    return dict(id=f"{row['task']}:{row['variation']}", **episode(row, ask))


def load_rows(task):
    if task == "scienceworld":
        path = ROOT / "data/splits/scienceworld_test.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (
            len(rows) != 1819
            or len({(r["task"], r["variation"]) for r in rows}) != 1819
        ):
            raise ValueError("Bad ScienceWorld test split")
        return rows
    path = ROOT / "eval/data/sciknoweval_l3_mcq_holdout.jsonl"
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "e548968a599df2c14710800df8a7369a564171c8f208bc45ec71e01e9ffa8adb"
    ):
        raise ValueError(
            "Rebuild the frozen holdout with scripts/prepare_sciknoweval_pilot.py"
        )
    return [json.loads(line) for line in raw.splitlines()]


def summarize(task, rows):
    n = len(rows)
    if not n:
        raise ValueError("Empty evaluation")
    if task == "sciknoweval":
        correct = sum(r["correct"] for r in rows)
        return dict(
            count=n,
            correct=correct,
            accuracy=correct / n,
            unparsed=sum(r["answer"] is None for r in rows),
        )
    wins = sum(r["success"] for r in rows)
    return dict(
        count=n,
        successes=wins,
        success_rate=wins / n,
        mean_raw_score=sum(r["score"] for r in rows) / n,
        termination_counts=dict(Counter(r["termination"] for r in rows)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["sciknoweval", "scienceworld"])
    p.add_argument("--url", default="http://127.0.0.1:8000/v1")
    p.add_argument(
        "--model", default="xinghe", help="Name advertised by the completions server"
    )
    p.add_argument("--tokenizer", default=str(ROOT / "models/Xinghe-X1-4B"))
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    rows = load_rows(args.task)
    examples = rows[: args.limit]
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.out.with_name(args.out.name + ".summary.json")
    if report_path.exists():
        p.error("Choose a fresh output path")
    with args.out.open("x", encoding="utf-8") as stream:
        for i, row in enumerate(examples, 1):
            item = evaluate(args, args.task, row)
            print(json.dumps(item, ensure_ascii=False), file=stream, flush=True)
            results.append(item)
            if i % 10 == 0:
                print(f"{i}/{len(examples)}", flush=True)
    summary = dict(
        model=args.model,
        task=args.task,
        full_split=len(examples) == len(rows),
        **summarize(args.task, results),
    )
    print(json.dumps(summary, indent=2))
    report_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
