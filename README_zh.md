<p align="center">
  <a href="https://xinghe-science.github.io/"><img src="docs/brand-logo.jpg" width="360" alt="科言星河"></a>
</p>
<p align="center">
  <a href="https://xinghe-science.github.io/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-06477F?style=flat-square"></a>
  <a href="https://huggingface.co/USTC-AGI/Xinghe-X1-4B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Xinghe--X1--4B-FFCA40?style=flat-square"></a>
  <a href="https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Xinghe--X1--4B-2478D2?style=flat-square"></a>
</p>
<p align="center">
  <a href="README.md">English</a> &nbsp; · &nbsp; <strong>简体中文</strong> &emsp; | &emsp;
  <a href="#模型对比">模型对比</a> &nbsp; · &nbsp;
  <a href="#快速开始">快速开始</a> &nbsp; · &nbsp;
  <a href="docs/training_zh.md">训练与融合</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">评测</a> &nbsp; · &nbsp;
  <a href="#关键实验">关键实验</a>
</p>

[![星河 Xinghe-X1-4B 与其他八个模型在科学推理和环境交互上的表现](docs/overview-zh.svg)](https://xinghe-science.github.io/#evaluation)

**星河 Xinghe-X1-4B** 是面向端侧部署的 4B 级科学基础模型。它可以回答生物、化学、材料和物理问题，也可以在模拟实验室里根据观察结果规划并执行多步操作。星河以 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 为基座，在华为昇腾上完成全部后训练，最终发布一套同时具备两种能力的 BF16 权重。

| 科学推理 | 环境交互 | 模拟器原始分 |
| :---: | :---: | :---: |
| 正确率 **75.31%** | 成功率 **71.80%** | 平均分 **58.13** |
| SciKnowEval 答对 305 / 405 题 | ScienceWorld 成功 1,306 / 1,819 次 | 覆盖 30 类任务 |

## 模型对比

| 模型 | 类别 | ScienceWorld 成功率 | SciKnowEval 正确率 |
| :--- | :--- | ---: | ---: |
| DeepSeek-V4.1-Flash † | 开源 · API | 45.63% | 69.05% |
| GPT-6.1-Sol † | 闭源 · API | 56.62% | 77.28% |
| Claude-Opus-5-5 † | 闭源 · API | 62.12% | **81.98%** |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) † | 开放权重 | 21.33% | 55.83% |
| [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) | 开放权重 | 19.90% | 51.60% |
| [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B) | 开放权重 | 3.63% | 25.19% |
| Gemma-3-4B-it † | 开放权重 | 2.53% | 31.60% |
| Phi-4-mini-instruct † | 开放权重 | 1.74% | 35.06% |
| **[Xinghe-X1-4B](https://huggingface.co/USTC-AGI/Xinghe-X1-4B)** | 本模型 | **71.80%** | 75.31% |

各列最高分加粗。† 为团队汇总成绩，部分评测细节未记录。星河、Spark 和 MiniCPM 均在 ScienceWorld easy 全量测试集（1,819 条）和 SciKnowEval L3 留出集（405 题）上各跑一次。

[交互对比](https://xinghe-science.github.io/#evaluation) · [评测协议](docs/evaluation.md) · [原始数据](data/evaluation.json)

## 技术路线

![分别训练两位专家，同时独立训练混合任务模型，再通过两次 TIES 融合为星河](docs/training.svg)

| 训练路线 | 数据与训练方式 | 入选检查点 |
| :--- | :--- | :--- |
| [科学推理专家](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | 3,234 道科学选择题，通过标准答案验证 | GRPO 101 → 续训 100 |
| [科学交互专家](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | 先学习 187 条示范轨迹，再在 3,592 个任务变体上与环境交互 | SFT 20 → GRPO 425 |
| [混合任务模型](https://huggingface.co/fishsure/Qwen3.5-4B-science-mixed-grpo) | 从同一基座独立起步，混合采样两类任务，共 16,288 次输入 | GRPO 509 |

第一次 TIES 融合两位专家，第二次 TIES 将所得模型与混合任务模型融合。两次融合都以原始 Qwen 权重为参考，部署时只需加载最终模型。[训练配置](docs/training_zh.md) · [融合代码](scripts/merge_ties.py) · [训练硬件](data/training-resources.json)

## 复现训练

[中文训练指南](docs/training_zh.md) · [English](docs/training.md) · [训练入口](train.py)

先预览训练流程。此命令只打印执行计划，无需下载模型或占用加速卡。

```bash
python train.py run --dry-run
```

**仅复现融合可用 CPU**。安装 [CPU 依赖](docs/training_zh.md#只用-cpu-复现发布权重)后，第一条命令会下载基座、两位专家和混训模型，执行两次 TIES 并校验全部权重分片。后两条命令需要[八卡昇腾环境](docs/training_zh.md#训练环境)。

| 目标 | 命令 |
| :--- | :--- |
| 从四份公开权重复现星河 | `python train.py rebuild` |
| 复用两位专家，重训混合任务模型并融合 | `python train.py run --use-experts` |
| 从 Qwen3.5-4B 训练三个模型并融合 | `python train.py run` |

最终模型保存在 `models/xinghe-rebuilt/`。直接使用发布版请看[快速开始](#快速开始)。

## 关键实验

### 01 · 推理准确率与输出长度

| 检查点 | 平均正确率 | 多数投票正确率 | 平均输出 tokens |
| :--- | ---: | ---: | ---: |
| Qwen3.5-4B | 55.73% | 63.21% | 2,859 |
| GRPO 101 | 68.94% | 72.59% | 2,900 |
| GRPO 303 | **72.35%** | 75.06% | 8,192 |
| CGE-GRPO 100 | 71.77% | **76.30%** | 3,159 |

与 GRPO 303 相比，CGE-GRPO 100 的平均输出长度**减少 61.44%**，平均正确率低 0.57 个百分点。[留出集 405 题 × 16 次采样](experiments/rl/sciknoweval-holdout.csv)。

> **实验 02–04 使用开发集** · SciKnowEval 404 题 × 16 次采样 · ScienceWorld 1,796 个任务变体

### 02 · 专家互补与线性融合

推理专家权重从 50% 提到 75% 时，SciKnowEval 正确率（橙）上升，ScienceWorld 成功率（蓝）从 **74.22% 降至 49.16%**。

<p align="center">
  <img width="49%" src="docs/expert-specialization-zh.svg" alt="两位专家相对基座的变化">
  <img width="49%" src="docs/expert-tradeoff-zh.svg" alt="五种线性融合比例">
</p>

### 03 · 两条训练路线与二次融合

二次 TIES 的问答正确率和任务成功率在这四组中最高，ScienceWorld 原始平均分从 66.11 降至 62.29。

<p align="center">
  <img width="49%" src="docs/two-route-reasoning-zh.svg" alt="各训练路线的问答正确率">
  <img width="49%" src="docs/two-route-agentic-zh.svg" alt="各训练路线的交互成功率">
</p>

### 04 · 多教师同策略蒸馏（OPD）的起点

使用相同教师和问题顺序训练 50 步后，从等权融合模型出发的学生在两项任务上都优于从基座出发的学生。OPD 仅用于对照。

<p align="center">
  <img width="49%" src="docs/opd-init-reasoning-zh.svg" alt="蒸馏前后的问答正确率">
  <img width="49%" src="docs/opd-init-agentic-zh.svg" alt="蒸馏前后的任务成功率">
</p>

<details>
<summary><strong>各检查点开发集成绩对比</strong></summary>

| 模型 | SciKnowEval | ScienceWorld |
| :--- | ---: | ---: |
| 推理专家 | 72.73% | 17.15% |
| 交互专家 | 54.44% | **79.12%** |
| 等权线性融合 | 69.23% | 74.22% |
| OPD · 基座起点 | 54.73% | 58.18% |
| OPD · 融合起点 | 70.06% | 77.51% |
| 混合 GRPO | 69.07% | 75.72% |
| 双专家 TIES | 72.40% | 77.56% |
| **Xinghe-X1-4B** | **73.21%** | 77.78% |

[全部 13 组对照](experiments/rl/development.csv)

</details>

<details>
<summary><strong>二次融合保留了哪些参数更新？</strong></summary>

在最终模型相对基座发生变化的参数坐标中，44.03% 仅由专家融合路线保留，30.75% 仅由混合训练路线保留，25.22% 由两条路线共同保留。[参数统计](data/parameter-analysis.json)

<p align="center">
  <img width="49%" src="docs/parameter-support-zh.svg" alt="二次融合后非零更新的来源">
  <img width="49%" src="docs/parameter-directions-zh.svg" alt="两条路线逐层更新方向的相似度">
</p>

</details>

<details>
<summary><strong>训练曲线 · 1,562 个训练步与 105 次验证</strong></summary>

![科学推理训练曲线](experiments/rl/reasoning.svg)
![交互训练曲线](experiments/rl/scienceworld.svg)
![混合训练曲线](experiments/rl/joint.svg)

[训练记录与 CSV 文件](experiments/rl/)

</details>

## 星河如何与环境交互

**锡的熔点是否高于 150 °C？** 在 ScienceWorld 测试变体 328 中，橙盒表示高于阈值，黄盒表示低于阈值。模型每轮输出一条动作，下一轮根据环境反馈、当前状态和交互历史继续决策。

| 轮次 | 模型原始动作 | 环境反馈 | 得分 |
| ---: | :--- | :--- | ---: |
| 1 | `go kitchen` | 进入厨房 | 6 |
| 2 | `focus on thermometer` | 选中温度计 | 39 |
| 3 | `focus on tin` | 选中锡 | 73 |
| 4 | `focus on orange box` | 选中橙盒 | **100** |

模拟器判定阈值选择正确。这条轨迹中没有出现温度读数。[交互回放](https://xinghe-science.github.io/#in-action) · [原始轨迹](data/scienceworld-trace.json) · [交互代码](src/science_posttrain/scienceworld_harness.py)

## 快速开始

建议使用 Python 3.12 运行评测客户端，ScienceWorld 还需在 `PATH` 中提供 Java。请在独立的推理环境中安装兼容当前硬件和 Qwen3.5 的 [vLLM](https://github.com/vllm-project/vllm)。

```bash
git clone https://github.com/AgentR1/Xinghe.git
cd Xinghe
python -m pip install -r requirements.txt
python scripts/download.py
python scripts/prepare_sciknoweval_pilot.py
```

在仓库根目录启动推理服务。

```bash
vllm serve models/Xinghe-X1-4B --served-model-name xinghe --max-model-len 16384
```

另开一个终端，进入同一目录，用少量样本检查两种任务。

```bash
python evaluate.py sciknoweval --limit 5 --out runs/qa-smoke.jsonl
python evaluate.py scienceworld --limit 2 --out runs/world-smoke.jsonl
```

## 开放资源

| 模型 | 代码 | 实验 |
| :--- | :--- | :--- |
| [Hugging Face](https://huggingface.co/USTC-AGI/Xinghe-X1-4B) | [训练与融合](docs/training_zh.md) | [训练曲线](experiments/rl/) |
| [ModelScope](https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B) | [完整评测](docs/evaluation.md) | [检查点对照](data/training-experiments.json) |
| [模型版本](models.lock.json) | [单元测试](tests/) | [技术说明](https://xinghe-science.github.io/technical-notes.html) |

<details>
<summary><strong>引用星河模型</strong></summary>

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

## 致谢

感谢**华为昇腾**为星河 Xinghe-X1-4B 提供算力支持。

代码采用 [Apache 2.0](LICENSE) 许可。项目素材、数据与模型权重的来源和使用条款见 [NOTICE](NOTICE.md)。
