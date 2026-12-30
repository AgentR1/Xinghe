<p align="center">
  <a href="https://xinghe-science.github.io/"><img src="docs/brand-logo.jpg" width="236" alt="科言星河"></a>
</p>
<p align="center">
  <a href="https://xinghe-science.github.io/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-06477F?style=flat-square"></a>
  <a href="https://huggingface.co/USTC-AGI/Xinghe-X1-4B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Xinghe--X1--4B-FFCA40?style=flat-square"></a>
  <a href="https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Xinghe--X1--4B-2478D2?style=flat-square"></a>
</p>
<p align="center">
  <strong>English</strong> &nbsp; · &nbsp; <a href="README_zh.md">简体中文</a> &emsp; | &emsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Evaluation</a> &nbsp; · &nbsp;
  <a href="experiments/rl/">Experiments</a>
</p>

[![Xinghe-X1-4B, an on-device scientific foundation model. Comparison of nine models on SciKnowEval and ScienceWorld.](docs/overview.svg)](https://xinghe-science.github.io/model.html#evaluation)

**Xinghe-X1-4B** is a 4B scientific model designed for on-device deployment. It answers questions in biology, chemistry, materials science and physics, and carries out multi-step tasks in a simulated laboratory. We post-trained [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) entirely on Huawei Ascend and combined both capabilities in a single BF16 checkpoint.

| Scientific reasoning | Interactive science | Simulator score |
| :---: | :---: | :---: |
| **75.31%** accuracy | **71.80%** success | **58.13** mean score |
| 305 / 405 SciKnowEval questions | 1,306 / 1,819 ScienceWorld episodes | 30 ScienceWorld task types |

The chart combines archived runs and team-reported comparisons. Xinghe uses one answer per question on a custom L3 holdout and one episode per variation on the ScienceWorld easy test split. [Scoring protocol](docs/evaluation.md) · [Nine-model data](data/evaluation.json) · [Release results](experiments/rl/release-test.csv)

## How Xinghe learns

![The two specialists are merged with TIES. A second merge combines their checkpoint with a separately trained joint GRPO policy.](docs/training.svg)

| Route | Data and training | Checkpoint |
| :--- | :--- | :--- |
| [Reasoning RL](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | 3,234 four-choice science questions with verifiable answers | GRPO 101 → continuation 100 |
| [Agentic RL](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | 187 demonstrations followed by online interaction over 3,592 training variations | SFT 20 → GRPO 425 |
| [Joint RL](scripts/prepare_joint.py) | 16,288 visits to questions and interactive tasks, starting from the same base | GRPO 509 |

The first TIES merge combines the two specialists. The second merges that checkpoint with the joint policy. Both stages measure parameter changes relative to the original Qwen model. [Training recipes](docs/training.md) · [Merge code](scripts/merge_ties.py) · [Hardware](data/training-resources.json)

## What each route contributes

On the development sets, the second merge achieved the highest accuracy and success rate of the four models below. The first merge retained the higher mean simulator score.

<p align="center">
  <img width="49%" src="docs/two-route-reasoning-en.svg" alt="Development accuracy rises from 55.83% at the base to 73.21% after the second merge">
  <img width="49%" src="docs/two-route-agentic-en.svg" alt="Development success rises from 23.05% at the base to 77.78% after the second merge">
</p>

These comparisons use 404 development questions with 16 samples each and 1,796 ScienceWorld development episodes. [All 13 comparisons](experiments/rl/development.csv)

<details>
<summary><strong>Specialization and the trade-off in linear merging</strong></summary>

The two specialists improve most on their own tasks. Increasing the reasoning specialist’s weight improves question answering while interactive success falls.

<p align="center">
  <img width="49%" src="docs/expert-specialization-en.svg" alt="Task-specific improvements over the base">
  <img width="49%" src="docs/expert-tradeoff-en.svg" alt="Accuracy and success at five linear mixing ratios">
</p>

</details>

<details>
<summary><strong>Which parameter updates survive the second merge?</strong></summary>

Among the final nonzero updates, 44.03% come from coordinates retained only by the specialist route, 30.75% only by the joint route and 25.22% by both. [Parameter statistics](data/parameter-analysis.json)

<p align="center">
  <img width="49%" src="docs/parameter-support-en.svg" alt="Source of nonzero updates after merging">
  <img width="49%" src="docs/parameter-directions-en.svg" alt="Layerwise similarity between the two routes">
</p>

</details>

<details>
<summary><strong>Training curves · 1,562 updates and 105 validation points</strong></summary>

![Reasoning training runs](experiments/rl/reasoning.svg)
![ScienceWorld training](experiments/rl/scienceworld.svg)
![Joint training](experiments/rl/joint.svg)

[Training archive and CSV files](experiments/rl/)

</details>

## Xinghe in action

**Is the melting point of tin above 150 °C?** In ScienceWorld test variation 328, the orange box represents “above” and the yellow box represents “below.” The model gets one action per turn. The harness supplies the simulator’s feedback, the updated state and the interaction history.

| Turn | Model action | Environment response | Score |
| ---: | :--- | :--- | ---: |
| 1 | `go kitchen` | You move to the kitchen. | 6 |
| 2 | `focus on thermometer` | You focus on the thermometer. | 39 |
| 3 | `focus on tin` | You focus on the tin. | 73 |
| 4 | `focus on orange box` | You focus on the orange box. | **100** |

The simulator accepted the threshold decision. The trace contains no temperature reading. [Replay the episode](https://xinghe-science.github.io/model.html#in-action) · [Raw trace](data/scienceworld-trace.json) · [Action harness](src/science_posttrain/scienceworld_harness.py)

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

## Open resources

| Model | Code | Experiments |
| :--- | :--- | :--- |
| [Hugging Face](https://huggingface.co/USTC-AGI/Xinghe-X1-4B) | [Training & merging](docs/training.md) | [Learning curves](experiments/rl/) |
| [ModelScope](https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B) | [Evaluation client](evaluate.py) | [Checkpoint comparisons](data/training-experiments.json) |
| [Pinned revisions](models.lock.json) | [Tests](tests/) | [Technical notes](https://xinghe-science.github.io/technical-notes.html) |

<details>
<summary><strong>Cite Xinghe-X1-4B</strong></summary>

```bibtex
@misc{xinghe_x1_4b,
  author       = {{USTC-AGI}},
  title        = {Xinghe-X1-4B},
  year         = {2026},
  howpublished = {Hugging Face model repository},
  url          = {https://huggingface.co/USTC-AGI/Xinghe-X1-4B}
}
```

</details>

## Acknowledgments

Built with [Qwen](https://github.com/QwenLM), [veRL](https://github.com/verl-project/verl), [SciKnowEval](https://huggingface.co/datasets/hicai-zju/SciKnowEval), [ScienceWorld](https://github.com/allenai/ScienceWorld) and [TIES-Merging](https://github.com/prateeky2806/ties-merging).

Code is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE.md) for the origin and terms of the project assets, data and model weights.
