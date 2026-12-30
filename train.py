"""Rebuild Xinghe-X1-4B from Qwen or reuse the two published specialists."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path("models/Qwen3.5-4B")
JOINT_REPO = "fishsure/Qwen3.5-4B-science-mixed-grpo"
REPOS = (
    "fishsure/Qwen3.5-4B-sciknoweval-expert",
    "fishsure/Qwen3.5-4B-scienceworld-expert",
)
JOINT_BASE = Path("models/Qwen3.5-4B-joint-base")
FIRST = Path("models/specialists-ties")
FINAL = Path("models/xinghe-rebuilt")
# name, launcher arguments, checkpoint directory, selected update
STAGES = {
    "grpo": (["run_sciknoweval_grpo_paper.sh"], "sciknoweval-paper-grpo", 101),
    "cge": (["run_sciknoweval_grpo_efficiency_ramp_200.sh"], "sciknoweval-cge", 100),
    "sft": (["run_scienceworld_gold_sft.sh"], "scienceworld-sft", 20),
    "world": (["run_scienceworld_grpo_v2.sh", "world"], "scienceworld-grpo", 425),
    "joint": (["run_scienceworld_grpo_v2.sh", "joint"], "joint-grpo", 509),
}


def checkpoint(stage):
    _, folder, step = STAGES[stage]
    path = Path("checkpoints") / folder / f"global_step_{step}"
    return path if stage == "sft" else path / "actor"


def exported(stage):
    return checkpoint(stage) / "merged_hf"


def specialists(reuse):
    if reuse:
        return tuple(Path("models") / repo.split("/")[-1] for repo in REPOS)
    return exported("cge"), exported("world")


def check_model(path):
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise ValueError(f"Missing {path / name}. Check the download or HF export.")
    index = path / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if not shards or shards != {
        p.name for p in path.glob("*.safetensors") if p.stat().st_size
    }:
        raise ValueError(f"Missing or unexpected weight shards in {path}")


def check_environment():
    """Probe once in a separate process so the controller holds no device context."""
    problems = []
    for cmd in ("bash", "java", "torchrun", "npu-smi"):
        if not shutil.which(cmd):
            problems.append(f"Missing command: {cmd}")
    if (
        shutil.which("java")
        and subprocess.run(["java", "-version"], check=False).returncode
    ):
        problems.append("java -version failed")
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    if (
        len(devices) != 8
        or len(set(devices)) != 8
        or not all(i.isdigit() for i in devices)
    ):
        problems.append("Expected eight distinct numbers in ASCEND_RT_VISIBLE_DEVICES")
    from importlib.util import find_spec

    for name in (
        "torch",
        "torch_npu",
        "vllm",
        "vllm_ascend",
        "ray",
        "tensordict",
        "torchdata",
        "transfer_queue",
        "scienceworld",
        "transformers",
        "huggingface_hub",
        "pandas",
        "pyarrow",
        "safetensors",
        "verl",
    ):
        if find_spec(name) is None:
            problems.append(f"Missing Python module: {name}")
    verl = find_spec("verl")
    if verl and verl.origin:
        root = Path(verl.origin).parent
        for file, marker in (
            (
                "trainer/ppo/core_algos.py",
                'register_adv_est("grpo_group_relative_length")',
            ),
            ("trainer/ppo/ray_trainer.py", '"global_step": global_step'),
            ("trainer/ppo/v1/trainer_base.py", "global_step=self.global_steps"),
            ("trainer/ppo/v1/utils.py", "global_step=global_step"),
            ("experimental/agent_loop/agent_loop.py", "has_mrope_media"),
        ):
            if not (root / file).exists() or marker not in (root / file).read_text():
                problems.append(
                    f"Missing veRL patch in {root / file}. Run bash scripts/setup_verl.sh"
                )
    print(f"Free disk: {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB")
    if problems:
        raise ValueError(
            "\n".join(problems) + "\nSee docs/training.md for prerequisites."
        )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch, torch_npu, vllm, vllm_ascend, scienceworld
from science_posttrain import fusion_rl_agent_loop, strict_multiturn_sft_dataset
n = torch.npu.device_count()
if n != 8:
    raise SystemExit(f'Expected 8 visible NPUs, got {n}')
print('Training imports and device visibility OK. Check availability with npu-smi info.')
""",
        ],
        check=True,
    )


def run(args):
    def call(*cmd):
        cmd = list(map(str, cmd))
        print("+", shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    def python(*cmd):
        call(sys.executable, *cmd)

    def prepare():
        for script in (
            "sciknoweval_pilot",
            "sciknoweval_grpo_smoke",
            "scienceworld_easy_full",
        ):
            python(f"scripts/prepare_{script}.py")
        python("-m", "scripts.prepare_joint")
        if not args.use_experts:
            if not args.tokenizer and not (BASE / "tokenizer.json").is_file():
                python("scripts/download.py", "Qwen/Qwen3.5-4B", "--tokenizer-only")
            python(
                "scripts/prepare_scienceworld_gold_sft.py",
                "--release",
                "--model-path",
                args.tokenizer or BASE,
            )

    def train(stage):
        script, folder, _ = STAGES[stage]
        source = {
            "joint": JOINT_BASE,
            "cge": exported("grpo"),
            "world": exported("sft"),
        }.get(stage, BASE)
        path = checkpoint(stage)
        if not args.dry_run:
            check_model(source)
            if stage == "sft":
                manifest = Path("data/processed/scienceworld_gold_sft/manifest.json")
                report = json.loads(manifest.read_text()) if manifest.exists() else {}
                if not all(
                    report.get(fold, {}).get("matches_release_ids")
                    for fold in ("train", "validation")
                ):
                    raise ValueError(
                        "Prepare the pinned SFT split with python train.py prepare first."
                    )
        call("bash", "scripts/" + script[0], *script[1:])
        if not args.dry_run and not (path / "fsdp_config.json").is_file():
            raise ValueError(
                f"Missing selected checkpoint {path}. See logs/{folder}.log"
            )
        python(
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            path,
            "--target_dir",
            exported(stage),
        )
        if not args.dry_run:
            check_model(exported(stage))

    def merge():
        left, right = specialists(args.use_experts)
        joint = args.joint or exported("joint")
        if not args.dry_run:
            for model in (JOINT_BASE, left, right, joint):
                check_model(model)
        for a, b, output in [(left, right, FIRST), (FIRST, joint, FINAL)]:
            python(
                "scripts/merge_ties.py",
                "--base",
                JOINT_BASE,
                "--left",
                a,
                "--right",
                b,
                "--density",
                "0.2",
                "--scale",
                "1",
                "--output",
                output,
            )
            if not args.dry_run:
                check_model(output)
        print(f"Final model: {FINAL}")

    if args.command == "check":
        check_environment()
        return
    if args.command == "prepare":
        prepare()
        return
    stages = [
        "download",
        "prepare",
        *(["joint"] if args.use_experts else STAGES),
        "merge",
    ]
    if args.command == "rebuild":
        stages = ["download", "merge"]
    elif args.command == "merge":
        stages = ["merge"]
    else:
        if args.start_at not in stages or args.stop_after not in stages:
            raise ValueError("Selected stage is unavailable with --use-experts.")
        stages = stages[stages.index(args.start_at) : stages.index(args.stop_after) + 1]
        if not stages:
            raise ValueError("--start-at must precede or equal --stop-after")
    if not args.dry_run and "merge" in stages:
        for dest in (FIRST, FINAL):
            for p in (dest, dest.with_suffix(".building")):
                if p.exists():
                    raise ValueError(
                        f"{p} exists. Move it aside or use a fresh checkout."
                    )
    if not args.dry_run and any(s in STAGES for s in stages):
        for s in stages:
            if s in STAGES:
                out = Path("checkpoints") / STAGES[s][1]
                if out.exists() and any(out.iterdir()):
                    raise ValueError(
                        f"{out} is not empty. Use --start-at for a later stage or a fresh checkout."
                    )
        check_environment()
        if args.use_experts and "download" not in stages and "merge" in stages:
            for model in specialists(True):
                check_model(model)
    aligned = False
    for i, stage in enumerate(stages, 1):
        print(f"\n[{i}/{len(stages)}] {stage}", flush=True)
        if stage in ("joint", "merge") and not aligned:
            python("scripts/prepare_joint_base.py")
            aligned = True
        if stage == "download":
            repos = ["Qwen/Qwen3.5-4B"]
            if args.use_experts:
                repos.extend(REPOS)
            if args.command == "rebuild":
                repos.append(JOINT_REPO)
            for repo in repos:
                python("scripts/download.py", repo)
                if not args.dry_run:
                    check_model(Path("models") / repo.split("/")[-1])
        elif stage == "prepare":
            prepare()
        elif stage == "merge":
            merge()
            if args.command == "rebuild":
                python("scripts/download.py", "--verify-rebuild", FINAL)
        else:
            train(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "check", help="Check the eight-NPU environment without training"
    )
    rebuild = commands.add_parser(
        "rebuild",
        help="Download the four pinned inputs, merge on CPU and verify the release",
    )
    rebuild.add_argument("--dry-run", action="store_true", help="Print the plan only")
    rebuild.set_defaults(
        use_experts=True, joint=Path("models") / JOINT_REPO.split("/")[-1]
    )
    for name, text in [
        ("prepare", "Build datasets only"),
        ("run", "Download, prepare, train, export and merge"),
        ("merge", "CPU merge using local models"),
    ]:
        p = commands.add_parser(name, help=text)
        p.add_argument(
            "--use-experts",
            action="store_true",
            help="Use the two published specialists and skip gold replay",
        )
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Print commands without modifying files or loading models",
        )
        if name == "prepare":
            p.add_argument(
                "--tokenizer", type=Path, help="Local Qwen tokenizer for gold replay"
            )
        if name == "run":
            choices = ["download", "prepare", *STAGES, "merge"]
            p.add_argument("--start-at", default="download", choices=choices)
            p.add_argument("--stop-after", default="merge", choices=choices)
        if name == "merge":
            p.add_argument(
                "--joint", type=Path, help="Local HF export of the joint policy"
            )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the data and checkpoint checks.")
    if args.command == "merge" and args.joint:
        args.joint = args.joint.resolve()
    if getattr(args, "tokenizer", None):
        args.tokenizer = args.tokenizer.resolve()
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT), os.getenv("PYTHONPATH", "")]
    )
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    if args.command == "run":
        args.tokenizer = args.joint = None
        overrides = {
            "OUTPUT_DIR",
            "MODEL_PATH",
            "TRAIN_FILE",
            "VAL_FILE",
            "RUN_NAME",
            "LOG_FILE",
            "TOTAL_STEPS",
            "TOTAL_EPOCHS",
            "SAVE_FREQ",
            "MAX_ACTOR_CKPT_TO_KEEP",
            "RESUME_MODE",
            "RESUME_FROM_PATH",
            "ADV_ESTIMATOR",
            "TRAIN_BATCH_SIZE",
        }
        if conflicts := overrides.intersection(os.environ):
            parser.error(
                "Unset conflicting launcher variables: " + ", ".join(sorted(conflicts))
            )
    try:
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"Xinghe: {e}\n")


if __name__ == "__main__":
    main()
