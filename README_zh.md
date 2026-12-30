<p align="center">
  <a href="https://xinghe-science.github.io/"><img src="docs/brand-logo.jpg" width="236" alt="科言星河"></a>
</p>
<p align="center">
  <a href="https://xinghe-science.github.io/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-06477F?style=flat-square"></a>
  <a href="https://huggingface.co/USTC-AGI/Xinghe-X1-4B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging%20Face-Xinghe--X1--4B-FFCA40?style=flat-square"></a>
  <a href="https://modelscope.cn/models/USTC-AGI/Xinghe-X1-4B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Xinghe--X1--4B-2478D2?style=flat-square"></a>
</p>
<p align="center">
  <a href="README.md">English</a> &nbsp; · &nbsp; <strong>简体中文</strong> &emsp; | &emsp;
  <a href="#快速开始">快速开始</a> &nbsp; · &nbsp;
  <a href="docs/training.md">训练与融合</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">评测</a> &nbsp; · &nbsp;
  <a href="experiments/rl/">实验结果</a>
</p>

[![星河 Xinghe-X1-4B 与其他八个模型在科学推理和环境交互上的表现](docs/overview-zh.svg)](https://xinghe-science.github.io/#evaluation)

**星河 Xinghe-X1-4B** 是面向端侧部署的 4B 级科学基础模型。它可以回答生物、化学、材料和物理问题，也可以在模拟实验室里根据观察结果规划并执行多步操作。星河以 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 为基座，在华为昇腾上完成全部后训练，最终发布一套同时具备两种能力的 BF16 权重。

| 科学推理 | 环境交互 | 模拟器原始分 |
| :---: | :---: | :---: |
| 正确率 **75.31%** | 成功率 **71.80%** | 平均分 **58.13** |
| SciKnowEval 答对 305 / 405 题 | ScienceWorld 成功 1,306 / 1,819 次 | 覆盖 30 类任务 |

图中包括归档评测和团队汇总的对照结果。星河在 SciKnowEval L3 自划分留出集上每题生成一次，在 ScienceWorld easy 测试集上每个任务变体运行一次。[评测协议](docs/evaluation.md) · [九模型数据](data/evaluation.json) · [发布版成绩](experiments/rl/release-test.csv)

## 技术路线

![分别训练两位专家，同时独立训练混合任务模型，再通过两次 TIES 融合为星河](docs/training.svg)

| 训练路线 | 数据与训练方式 | 入选检查点 |
| :--- | :--- | :--- |
| [科学推理专家](https://huggingface.co/fishsure/Qwen3.5-4B-sciknoweval-expert) | 3,234 道科学选择题，通过标准答案验证 | GRPO 101 → 续训 100 |
| [科学交互专家](https://huggingface.co/fishsure/Qwen3.5-4B-scienceworld-expert) | 先学习 187 条示范轨迹，再在 3,592 个任务变体上与环境交互 | SFT 20 → GRPO 425 |
| [混合任务模型](scripts/prepare_joint.py) | 从同一基座独立起步，混合采样两类任务，共 16,288 次输入 | GRPO 509 |

第一次 TIES 融合两位专家，第二次 TIES 将所得模型与混合任务模型融合。两次融合都以原始 Qwen 权重为参考，部署时只需加载最终模型。[训练配置](docs/training.md) · [融合代码](scripts/merge_ties.py) · [训练硬件](data/training-resources.json)

## 两条路线各自带来了什么

在下图对比的四个模型中，二次融合模型在开发集上的问答正确率和交互成功率最高，第一次融合模型的环境平均分更高。

<p align="center">
  <img width="49%" src="docs/two-route-reasoning-zh.svg" alt="开发集问答正确率从基座的 55.83% 提升至二次融合的 73.21%">
  <img width="49%" src="docs/two-route-agentic-zh.svg" alt="开发集交互成功率从基座的 23.05% 提升至二次融合的 77.78%">
</p>

开发集对照使用 404 道 SciKnowEval 题目，每题采样 16 次，以及 1,796 个 ScienceWorld 任务变体。[查看全部 13 组对照](experiments/rl/development.csv)

<details>
<summary><strong>专项训练与线性融合的取舍</strong></summary>

两位专家各自在擅长的任务上提升最大。线性融合时，随着推理专家权重上升，问答正确率提高，环境交互成功率下降。

<p align="center">
  <img width="49%" src="docs/expert-specialization-zh.svg" alt="两位专家相对基座的表现变化">
  <img width="49%" src="docs/expert-tradeoff-zh.svg" alt="五种线性融合比例下的问答正确率和交互成功率">
</p>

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
| [Hugging Face](https://huggingface.co/USTC-AGI/Xinghe-X1-4B) | [训练与融合](docs/training.md) | [训练曲线](experiments/rl/) |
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

代码采用 [Apache 2.0](LICENSE) 许可。项目素材、数据与模型权重的来源和使用条款见 [NOTICE](NOTICE.md)。
