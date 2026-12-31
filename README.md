<p align="center">
  <a href="https://xinghe-science.github.io/"><img src="docs/brand-logo.jpg" width="360" alt="科言星河"></a>
</p>
<p align="center">
  <a href="https://xinghe-science.github.io/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-06477F?style=flat-square"></a>
  <a href="https://huggingface.co/USTC-AGI/Xinghe-X1-4B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Xinghe--X1--4B-FFCA40?style=flat-square"></a>
  <a href="https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Xinghe--X1--4B-2478D2?style=flat-square"></a>
</p>
<p align="center">
  <strong>English</strong> &nbsp; · &nbsp; <a href="README_zh.md">简体中文</a> &emsp; | &emsp;
  <a href="#model-comparison">Benchmarks</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Evaluation</a> &nbsp; · &nbsp;
  <a href="#key-experiments">Experiments</a>
</p>

[![Xinghe-X1-4B, an on-device scientific foundation model. Comparison of nine models on SciKnowEval and ScienceWorld.](docs/overview.svg)](https://xinghe-science.github.io/model.html#evaluation)

**Xinghe-X1-4B** is a 4B scientific model designed for on-device deployment. It answers questions in biology, chemistry, materials science and physics, and carries out multi-step tasks in a simulated laboratory. We post-trained [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) entirely on Huawei Ascend and combined both capabilities in a single BF16 checkpoint.

| Scientific reasoning | Interactive science | Simulator score |
| :---: | :---: | :---: |
| **75.31%** accuracy | **71.80%** success | **58.13** mean score |
| 305 / 405 SciKnowEval questions | 1,306 / 1,819 ScienceWorld episodes | 30 ScienceWorld task types |

## Model comparison

| Model | Category | ScienceWorld success | SciKnowEval accuracy |
| :--- | :--- | ---: | ---: |
| DeepSeek-V4.1-Flash † | Open-source · API | 45.63% | 69.05% |
| GPT-6.1-Sol † | Proprietary · API | 56.62% | 77.28% |
| Claude-Opus-5-5 † | Proprietary · API | 62.12% | **81.98%** |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) † | Open weights | 21.33% | 55.83% |
| [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) | Open weights | 19.90% | 51.60% |
| [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B) | Open weights | 3.63% | 25.19% |
| Gemma-3-4B-it † | Open weights | 2.53% | 31.60% |
| Phi-4-mini-instruct † | Open weights | 1.74% | 35.06% |
| **[Xinghe-X1-4B](https://huggingface.co/USTC-AGI/Xinghe-X1-4B)** | Ours | **71.80%** | 75.31% |

**Bold** marks the best score in each column. † Team-reported results with incomplete protocol details. Xinghe, Spark and MiniCPM use the 1,819-episode easy test and the 405-question L3 holdout, one run per example.

[Interactive comparison](https://xinghe-science.github.io/model.html#evaluation) · [Protocol](docs/evaluation.md) · [Source data](data/evaluation.json)

## How Xinghe learns

![The two specialists are merged with TIES. A second merge combines their checkpoint with a separately trained joint GRPO policy.](docs/training.svg)

| Route | Data and training | Checkpoint |
| :--- | :--- | :--- |
| [Reasoning RL](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | 3,234 four-choice science questions with verifiable answers | GRPO 101 → continuation 100 |
| [Agentic RL](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | 187 demonstrations followed by online interaction over 3,592 training variations | SFT 20 → GRPO 425 |
| [Joint RL](https://huggingface.co/fishsure/Qwen3.5-4B-science-mixed-grpo) | 16,288 visits to questions and interactive tasks, starting from the same base | GRPO 509 |

The first TIES merge combines the two specialists. The second merges that checkpoint with the joint policy. Both stages measure parameter changes relative to the original Qwen model. [Training recipes](docs/training.md) · [Merge code](scripts/merge_ties.py) · [Hardware](data/training-resources.json)

## Train Xinghe

[Training guide](docs/training.md) · [简体中文](docs/training_zh.md) · [Training entry point](train.py)

Preview the pipeline on any machine with Python. This command downloads nothing.

```bash
python train.py run --dry-run
```

**Reproduce the release on CPU** with the [CPU dependencies](docs/training.md#rebuild-on-cpu). The first command downloads the base, both specialists and the joint policy, runs both TIES merges and verifies all five weight shards. Only the two training commands require the [eight-NPU environment](docs/training.md#environment).

| Goal | Command |
| :--- | :--- |
| Rebuild Xinghe from public checkpoints | `python train.py rebuild` |
| Reuse both specialists, retrain the joint policy and merge | `python train.py run --use-experts` |
| Train all three policies from Qwen3.5-4B and merge | `python train.py run` |

All routes write to `models/xinghe-rebuilt/`. To use the published model directly, see [Quick start](#quick-start).

## Key experiments

### 01 · Reasoning accuracy and output length

| Checkpoint | Mean accuracy | Majority vote | Mean tokens |
| :--- | ---: | ---: | ---: |
| Qwen3.5-4B | 55.73% | 63.21% | 2,859 |
| GRPO 101 | 68.94% | 72.59% | 2,900 |
| GRPO 303 | **72.35%** | 75.06% | 8,192 |
| CGE-GRPO 100 | 71.77% | **76.30%** | 3,159 |

CGE-GRPO 100 used **61.44% fewer tokens** than GRPO 303, with mean accuracy 0.57 percentage points lower. [405 holdout questions × 16 samples](experiments/rl/sciknoweval-holdout.csv).

> **Development sets for 02–04** · 404 SciKnowEval questions × 16 samples · 1,796 ScienceWorld episodes

### 02 · Specialist trade-offs

Raising the reasoning weight from 50% to 75% helped SciKnowEval (orange) but reduced ScienceWorld success (blue) from **74.22% to 49.16%**.

<p align="center">
  <img width="49%" src="docs/expert-specialization-en.svg" alt="Specialists relative to Qwen3.5-4B">
  <img width="49%" src="docs/expert-tradeoff-en.svg" alt="Five linear mixing ratios">
</p>

### 03 · Two-stage fusion

The second TIES merge ranked first on accuracy and success rate among these four checkpoints. Mean ScienceWorld score fell from 66.11 to 62.29.

<p align="center">
  <img width="49%" src="docs/two-route-reasoning-en.svg" alt="SciKnowEval accuracy by training route">
  <img width="49%" src="docs/two-route-agentic-en.svg" alt="ScienceWorld success by training route">
</p>

### 04 · Student initialization for on-policy distillation

After 50 OPD updates with the same teachers and queries, the 50/50 merge initialization led on both tasks. We used OPD only for comparison.

<p align="center">
  <img width="49%" src="docs/opd-init-reasoning-en.svg" alt="SciKnowEval before and after OPD">
  <img width="49%" src="docs/opd-init-agentic-en.svg" alt="ScienceWorld before and after OPD">
</p>

<details>
<summary><strong>Development results by checkpoint</strong></summary>

| Model | SciKnowEval | ScienceWorld |
| :--- | ---: | ---: |
| Reasoning specialist | 72.73% | 17.15% |
| Interactive specialist | 54.44% | **79.12%** |
| Linear merge · 50/50 | 69.23% | 74.22% |
| OPD · base init. | 54.73% | 58.18% |
| OPD · merge init. | 70.06% | 77.51% |
| Joint GRPO | 69.07% | 75.72% |
| Specialist TIES | 72.40% | 77.56% |
| **Xinghe-X1-4B** | **73.21%** | 77.78% |

[All 13 comparisons](experiments/rl/development.csv)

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

We thank **Huawei Ascend** for providing computing resources for Xinghe-X1-4B.

Built with [Qwen](https://github.com/QwenLM), [veRL](https://github.com/verl-project/verl), [SciKnowEval](https://huggingface.co/datasets/hicai-zju/SciKnowEval), [ScienceWorld](https://github.com/allenai/ScienceWorld) and [TIES-Merging](https://github.com/prateeky2806/ties-merging).

Code is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE.md) for the origin and terms of the project assets, data and model weights.
