# Training and merging

[Home](../README.md) · [Evaluation](evaluation.md) · [Training curves](../experiments/rl/README.md)

![Training routes](training.svg)

## Environment

The reference runs used a single node with eight 64 GiB Ascend 910 devices, veRL 0.9.0, vLLM and the Ascend backend. See the [hardware record](../data/training-resources.json). Use a Linux training environment with Python 3.12, Java, a compatible CANN environment and matching PyTorch, torch-npu, vLLM and vLLM-Ascend packages. The evaluation requirements alone do not install this stack.

Run the following from the Xinghe root in that environment. Use a fresh veRL checkout for these patches. The last patch enables the scheduled efficiency bonus for V1.

```bash
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
VERL_DIR="$(cd .. && pwd)/verl-xinghe"
git clone -b v0.9.0 --depth 1 https://github.com/verl-project/verl.git "$VERL_DIR"
for patch in "$PWD"/patches/verl_*.patch; do
    git -C "$VERL_DIR" apply "$patch"
done
git -C "$VERL_DIR" apply "$PWD/patches/optional/forward_v1_step.patch"
python -m pip install -e "$VERL_DIR" --no-deps
python -m pip install -r requirements.txt
python scripts/download.py Qwen/Qwen3.5-4B
```

The editable installation assumes the trainer dependencies are already installed in the Ascend environment. The [runtime helpers](../patches/scienceworld_runtime/) are enabled only for the interaction and joint jobs. Run one training command at a time on an available node.

## Data

```bash
python scripts/prepare_sciknoweval_pilot.py
python scripts/prepare_sciknoweval_grpo_smoke.py
python scripts/prepare_scienceworld_easy_full.py
python scripts/prepare_scienceworld_gold_sft.py
python -m scripts.prepare_joint
```

| Source | Training pool | Development | Periodic monitor | Final evaluation |
| :--- | ---: | ---: | ---: | ---: |
| SciKnowEval L3 | 3,234 | 404 | 32 | 405 |
| ScienceWorld | 3,592 | 1,796 | 89 | 1,819 |

The preparation scripts download the original SciKnowEval file and ScienceWorld gold paths. The SFT script replays demonstrations without simplifications and keeps successful trajectories within 80 steps and 16,384 tokens. The original run retained 187 train trajectories across 25 tasks. Online interaction uses the easy environment.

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
bash scripts/run_scienceworld_grpo_v2.sh joint
export_policy checkpoints/joint-grpo/global_step_509/actor
```

The joint policy starts directly from Qwen3.5-4B. Its [schedule](../scripts/prepare_joint.py) allocates 12,883 question visits and 3,405 simulator visits across 509 updates. Each batch has 32 inputs and four rollouts per input. Data loading preserves the scheduled order. The two domains use separate [agent loops](../configs/joint.yaml) with task rewards and a shared policy.

## Two-stage TIES

Both merges use the same original Qwen checkpoint as their reference. The CPU implementation finds a global magnitude threshold separately for each input update, elects signs and averages the agreeing updates. Boundary ties may retain more than 20% of coordinates.

```bash
BASE=models/Qwen3.5-4B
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
