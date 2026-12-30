<p align="center">
  <a href="https://xinghe-science.github.io/"><img src="docs/brand-logo.jpg" width="318" alt="科言星河"></a>
</p>
<h1 align="center">Xinghe-X1-4B</h1>
<p align="center"><strong>Scientific reasoning and interactive experiments in one 4B model</strong></p>
<p align="center">
  <a href="https://xinghe-science.github.io/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-06477F?style=flat-square"></a>
  <a href="https://huggingface.co/USTC-AGI/Xinghe-X1-4B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Xinghe--X1--4B-FFCA40?style=flat-square"></a>
  <a href="https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Xinghe--X1--4B-2478D2?style=flat-square"></a>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training &amp; merging</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Evaluation</a> &nbsp; · &nbsp;
  <a href="experiments/rl/README.md">训练曲线与实验结果</a>
</p>

**Xinghe-X1-4B** answers science questions and acts in a simulated laboratory. Given a question, it selects an answer. Given a goal in ScienceWorld, it issues one action at a time, reads the simulator’s feedback and decides what to do next.

## Release results

| Benchmark | Evaluation set | Metric | Xinghe-X1-4B |
| :--- | :--- | :--- | ---: |
| SciKnowEval | L3 four-choice holdout · 405 questions | Accuracy | **75.31%** |
| ScienceWorld | Easy test · 1,819 episodes | Success rate | **71.80%** |
| ScienceWorld | Easy test · 1,819 episodes | Mean raw score | **58.13** |

One generation per question and one episode per task variation. The SciKnowEval holdout is a project split drawn from four scientific disciplines. [Release counts](experiments/rl/release-test.csv) · [Settings and model hashes](data/evaluation.json) · [Development comparisons](experiments/rl/development.csv)

## How we built Xinghe

<p align="center"><img src="docs/training.svg" width="100%" alt="Qwen3.5-4B branches into a reasoning specialist, an interactive specialist and a jointly trained policy. TIES merges the specialists first, then combines their result with the joint policy."></p>

We trained two specialists from [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and trained a third policy on both tasks together. Two rounds of TIES combine these policies into a single checkpoint. Inference requires only the released model.

| Route | Training | Selected checkpoint |
| :--- | :--- | :--- |
| [Scientific reasoning](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | SciKnowEval · 3,234 questions | GRPO 101 → continuation 100 |
| [Interactive science](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | Demonstrations → ScienceWorld easy | SFT 20 → GRPO 425 |
| [Joint policy](scripts/prepare_joint.py) | 16,288 prompt visits across both tasks | GRPO 509 |

<details>
<summary><strong>View training curves and checkpoint comparisons</strong></summary>

#### Scientific reasoning

![GRPO, PPO and continuation training](experiments/rl/reasoning.svg)

#### Interactive science

![ScienceWorld training](experiments/rl/scienceworld.svg)

#### Joint policy

![Mixed training](experiments/rl/joint.svg)

[Explore the complete experiment archive](experiments/rl/README.md)

</details>

## Quick start

Use Python 3.12 for the evaluation client. ScienceWorld also requires Java on `PATH`. Install [vLLM](https://github.com/vllm-project/vllm) in a serving environment compatible with your hardware and Qwen3.5.

```bash
git clone https://github.com/AgentR1/Xinghe.git
cd Xinghe
python -m pip install -r requirements.txt
python scripts/download.py
python scripts/prepare_sciknoweval_pilot.py
```

Start the model server from the repository root.

```bash
vllm serve models/Xinghe-X1-4B --served-model-name xinghe --max-model-len 16384
```

In a second terminal, run a short evaluation from the same directory.

```bash
python evaluate.py sciknoweval --limit 5 --out runs/qa-smoke.jsonl
python evaluate.py scienceworld --limit 2 --out runs/world-smoke.jsonl
```

[Run both full evaluations →](docs/evaluation.md) &nbsp; [Train the policies and reproduce the merge →](docs/training.md)

## Resources

- [Experiment archive](experiments/rl/) covers 1,562 training steps, 105 validation points and 13 development comparisons.
- [Model revisions](models.lock.json) pin the base, specialists and released checkpoint.
- [ScienceWorld harness](src/science_posttrain/scienceworld_harness.py) defines the observation format, action syntax and chat templates.
- [Two-stage TIES](scripts/merge_ties.py) computes global thresholds on CPU and writes sharded safetensors.

## Acknowledgments

Built with [Qwen](https://github.com/QwenLM), [veRL](https://github.com/verl-project/verl), [SciKnowEval](https://huggingface.co/datasets/hicai-zju/SciKnowEval), [ScienceWorld](https://github.com/allenai/ScienceWorld) and [TIES-Merging](https://github.com/prateeky2806/ties-merging).

Code is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE.md) for the origin and terms of the project assets, data and model weights.
