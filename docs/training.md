# Training and merging

[Home](../README.md) · [中文指南](training_zh.md) · [Evaluation](evaluation.md) · [Training curves](../experiments/rl/README.md)

![Training routes](training.svg)

Both specialists and [joint GRPO step 509](https://huggingface.co/fishsure/Qwen3.5-4B-science-mixed-grpo) are public. You can reproduce the release on CPU or [download the final model](../README.md#quick-start) for inference.

## Rebuild on CPU

From the repository root, use a fresh Linux environment with Python 3.12 and at least 60 GB of free disk. This route needs no training data, accelerators or veRL.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'huggingface-hub>=1.5,<2' 'safetensors>=0.6'
python train.py rebuild
```

The command downloads [pinned revisions](../models.lock.json) of Qwen3.5-4B, the SciKnowEval and ScienceWorld specialists and joint GRPO step 509. It runs both TIES merges and checks the SHA-256 of all five weight shards in `models/xinghe-rebuilt/` against the release. Preview with `python train.py rebuild --dry-run`. Use a fresh working directory to avoid output conflicts.

## Environment

Run from the repository root. Use a dedicated Linux environment with Python 3.12, Git, Java on PATH, CANN and a working PyTorch / torch-npu / vLLM / vLLM-Ascend installation. The [reference node](../data/training-resources.json) has eight 64 GiB Ascend 910 devices. The training launchers assume access to all eight. Check free disk space for multiple FSDP checkpoints including optimizer state, HF exports and two 9 GB merges.

```bash
# Preview without installing the stack, downloading data or starting workers
python train.py run --dry-run

# In the Ascend training environment
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m pip install -r requirements-training.txt
bash scripts/setup_verl.sh
python train.py check
npu-smi info
```

[setup_verl.sh](../scripts/setup_verl.sh) clones veRL [v0.9.0](https://github.com/verl-project/verl/tree/483b8a009ba3a97563edee3a19887e4862b8094a) into `.deps/verl`, verifies the commit, applies four patches including the V1 reward schedule, and installs the checkout in editable mode. Set `VERL_DIR` to use another dedicated checkout. Use `--patch-only` to skip pip. The training requirements cover Python helpers. Install the platform libraries from a matching Ascend image first. The check reports missing imports, patches, Java, free disk and visible devices. It cannot confirm available device memory or collective communication.

**Environment reference**. The current project host has PyTorch `2.10.0+cpu` with torch-npu `2.10.0.post4`, vLLM `0.23.0+empty` with vLLM-Ascend `0.23.1.dev17+g04a4549f9`, and TransferQueue `0.1.11.dev0`. This snapshot includes development builds. Use a compatible Ascend image. The public requirements follow veRL 0.9.0's TransferQueue pin of `0.1.8`. An end-to-end eight-device retraining run with these public dependencies remains unverified.

## Run one route

```bash
# A. Reuse public experts. Runs joint GRPO and both merges.
python train.py run --use-experts
```

```bash
# B. Rebuild both specialists, the independent joint policy and both merges.
python train.py run
```

The controller downloads pinned snapshots, prepares data, runs the requested stages sequentially, exports the selected FSDP checkpoints, then writes `models/specialists-ties/` and `models/xinghe-rebuilt/`. Each launcher writes to `logs/`. Use separate clean working directories for different runs. Existing training and merge outputs are protected.

| Stage | Input | Training steps | Export step |
| :--- | :--- | ---: | ---: |
| grpo | Qwen · SciKnowEval | 101 | 101 |
| cge | grpo export | 200 | 100 |
| sft | Qwen · ScienceWorld demonstrations | 20 | 20 |
| world | sft export | 449 | 425 |
| joint | Qwen · both tasks | 509 | 509 |

Use `--start-at` and `--stop-after` for stage boundaries. This does not restore an interrupted optimizer. The separate commands below show how to export an existing checkpoint. A staged run with public experts looks like this.

```bash
python train.py run --use-experts --stop-after prepare
python train.py run --use-experts --start-at joint
```

## CPU-only checks

Build both RL datasets and the joint schedule without downloading any model weights. Omit `--use-experts` to also replay SFT with Java and the pinned Qwen tokenizer. The [split manifests](../data/splits/) hold sample IDs and checksums.

```bash
python -m pip install -r requirements.txt
python train.py prepare --use-experts
```

To merge with an existing HF joint export, install a compatible PyTorch build and run the following. The two public experts and Qwen need about 28 GB before merging.

```bash
python scripts/download.py Qwen/Qwen3.5-4B
python scripts/download.py fishsure/Qwen3.5-4B-sciknoweval-expert
python scripts/download.py fishsure/Qwen3.5-4B-scienceworld-expert
python train.py merge --use-experts --joint /path/to/joint-hf
```

## Evaluate the rebuilt model

Use the same tokenizer for the server and client. Start vLLM in a separate serving environment.

```bash
vllm serve models/xinghe-rebuilt --served-model-name xinghe --max-model-len 16384
```

In the client environment, prepare the holdout if you skipped data preparation, then run both [full evaluations](evaluation.md).

```bash
python scripts/prepare_sciknoweval_pilot.py
python evaluate.py sciknoweval --tokenizer models/xinghe-rebuilt --out runs/rebuilt-qa.jsonl
python evaluate.py scienceworld --tokenizer models/xinghe-rebuilt --out runs/rebuilt-world.jsonl
```

## Manual steps

The following sections describe the individual commands behind [train.py](../train.py). Use these for custom experiments or to inspect a single stage. Start at the step you need.

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
python scripts/download.py Qwen/Qwen3.5-4B
```

## Data

```bash
python scripts/prepare_sciknoweval_pilot.py
python scripts/prepare_sciknoweval_grpo_smoke.py
python scripts/prepare_scienceworld_easy_full.py
python scripts/prepare_scienceworld_gold_sft.py --release
python -m scripts.prepare_joint
```

| Source | Training pool | Development | Periodic monitor | Final evaluation |
| :--- | ---: | ---: | ---: | ---: |
| SciKnowEval L3 | 3,234 | 404 | 32 | 405 |
| ScienceWorld | 3,592 | 1,796 | 89 | 1,819 |

The preparation scripts download the original SciKnowEval file and ScienceWorld gold paths. The SFT script uses the compact demonstration prompts from the original run. It replays demonstrations without simplifications and keeps successful trajectories within 80 steps and 16,384 tokens. The original run retained 187 train trajectories across 25 tasks. Online interaction uses the easy environment.

## Specialist training

Define the export helper once in your shell. It converts veRL FSDP checkpoints to Hugging Face format.

```bash
export_policy() {
    python -m verl.model_merger merge --backend fsdp \
        --local_dir "$1" --target_dir "$1/merged_hf"
}
```

### Scientific reasoning

```bash
bash scripts/run_sciknoweval_grpo_paper.sh
export_policy checkpoints/sciknoweval-paper-grpo/global_step_101/actor
bash scripts/run_sciknoweval_grpo_efficiency_ramp_200.sh
export_policy checkpoints/sciknoweval-cge/global_step_100/actor
```

Each update samples eight responses for each of 32 questions. The [verifier](../rewards/science_reward.py) gives up to 0.95 for correctness and 0.05 for format. The continuation starts from exported weights with a fresh optimizer. Its configured length bonus ranks correct answers within each group, with a ten-step warmup and a forty-step ramp to 0.03. The continuation runs for 200 updates. Use step 100 for merging.

The separate [PPO launcher](../scripts/run_sciknoweval_ppo_paper.sh) reproduces the comparison recipe. It is outside the release path.

### Interactive science

```bash
bash scripts/run_scienceworld_gold_sft.sh
export_policy checkpoints/scienceworld-sft/global_step_20
bash scripts/run_scienceworld_grpo_v2.sh world
export_policy checkpoints/scienceworld-grpo/global_step_425/actor
```

Each update samples four trajectories for each of eight tasks. The [agent loop](../src/science_posttrain/scienceworld_agent_loop.py) masks simulator feedback out of the policy loss. Completed episodes receive a bonus for fewer steps. The monitor runs every 25 updates. Select step 425 from the 449-step run.

## Joint training

```bash
python scripts/prepare_joint_base.py
bash scripts/run_scienceworld_grpo_v2.sh joint
export_policy checkpoints/joint-grpo/global_step_509/actor
```

[prepare_joint_base.py](../scripts/prepare_joint_base.py) recreates the training metadata with MTP disabled. It verifies the shared vocabulary and seven known audio/TTS markers, copies only the configuration and tokenizer assets from the pinned reference export and links the original Qwen weights. Keep the Qwen directory in place. No trained parameters enter the joint initialization.

The joint policy starts directly from Qwen3.5-4B. Its [schedule](../scripts/prepare_joint.py) allocates 12,883 question visits and 3,405 simulator visits across 509 updates. Each batch has 32 inputs and four rollouts per input. Data loading preserves the scheduled order. The two domains use separate [agent loops](../configs/joint.yaml) with task rewards and a shared policy.

## Two-stage TIES

Both merges use the same original Qwen checkpoint as their reference. The CPU implementation finds a global magnitude threshold separately for each input update, elects signs and averages the agreeing updates. Boundary ties may retain more than 20% of coordinates.

```bash
python scripts/prepare_joint_base.py
BASE=models/Qwen3.5-4B-joint-base
SKE=checkpoints/sciknoweval-cge/global_step_100/actor/merged_hf
WORLD=checkpoints/scienceworld-grpo/global_step_425/actor/merged_hf
JOINT=checkpoints/joint-grpo/global_step_509/actor/merged_hf

python scripts/merge_ties.py --base "$BASE" --left "$SKE" --right "$WORLD" \
    --density 0.2 --scale 1 --output models/specialists-ties
python scripts/merge_ties.py --base "$BASE" --left models/specialists-ties --right "$JOINT" \
    --density 0.2 --scale 1 --output models/xinghe-rebuilt
```

Use fresh output directories. Each contains the sharded checkpoint, tokenizer and a `ties_manifest.json` with the measured thresholds, retention fractions and hashes.

To skip specialist training, download both published experts and set `SKE` and `WORLD` to the corresponding folders before the first merge. The second merge still needs the joint policy.

```bash
python scripts/download.py fishsure/Qwen3.5-4B-sciknoweval-expert
python scripts/download.py fishsure/Qwen3.5-4B-scienceworld-expert
SKE=models/Qwen3.5-4B-sciknoweval-expert
WORLD=models/Qwen3.5-4B-scienceworld-expert
```

For the exact released weights, run `python scripts/download.py`. New training runs can differ due to rollout sampling, simulator behavior and software versions.

## Reproduction checks

Replaying the two CPU merges with the original three checkpoints reproduced all five release shard SHA-256 hashes. Compare the two `ties_manifest.json` files against the [reference hashes](../data/merge-reference.json). The manifest records both input and output digests. The public Qwen snapshot and both published specialists match the original input weight hashes.

Gold replay uses the compact SFT prompts and [archived IDs](../data/splits/scienceworld_sft.json) separately from the online RL harness. Inspect `data/processed/scienceworld_gold_sft/manifest.json` for the ID, action and message comparisons for the 187 training and 25 validation trajectories.

A missing SFT example stops preparation. Simulator ordering, observations and episode termination can vary even with identical task IDs. Action and message differences are recorded as warnings. For an offline, byte-level release check use `python scripts/download.py --verify-rebuild models/xinghe-rebuilt`. Evaluate independent retraining runs on the full benchmarks.
