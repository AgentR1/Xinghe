# 星河 Xinghe-X1-4B · RL 训练记录

[科学推理](#reasoning) · [交互任务](#agentic) · [混合训练与融合](#joint) · [数据与复现](#reproduce)

星河沿两条路线完成后训练。一条路线分别训练科学推理专家和交互专家，再用 TIES 融合。另一条路线从 Qwen3.5-4B 出发进行混合 GRPO。最后将两条路线的模型再做一次 TIES 融合。发布模型的成绩单独评测，训练曲线对应融合前的各次运行。

| 发布模型 | SciKnowEval L3 正确率 | ScienceWorld easy 成功率 | 环境平均分 |
| --- | ---: | ---: | ---: |
| [Xinghe-X1-4B](https://huggingface.co/USTC-AGI/Xinghe-X1-4B) | **75.31%**（305/405） | **71.80%**（1,306/1,819） | **58.13** |

[发布版测试 CSV](release-test.csv) · [评测配置和权重哈希](../../data/evaluation.json) · [昇腾训练环境](../../data/training-resources.json)

发布版在 SciKnowEval 每题生成一次。下方的训练监测、16 次采样实验和完整开发集结果各自采用独立口径。三张图均来自日志，保留原始波动，验证点之间仅以直线连接。虚线标出后续使用的检查点。

<a id="reasoning"></a>
## 1. 科学推理 · SciKnowEval

GRPO 和 PPO 从相同基座起步。GRPO 第 101 步后分为两支，一支继续训练至第 303 步，另一支从第 101 步权重重新开始计步，训练 200 步，选用续训第 100 步作为推理专家。图表中用 CGE-GRPO 标记这次续训。

![科学推理训练的批次得分、回答长度和固定验证集奖励。普通 GRPO 后期回答长度逼近 8192，CGE-GRPO 续训期间低于该上限。](reasoning.svg)

[GRPO 逐步记录](grpo.csv) · [PPO 逐步记录](ppo.csv) · [CGE-GRPO 逐步记录](cge-grpo.csv) · [留出集结果](sciknoweval-holdout.csv)

训练用 3,234 题。图中验证奖励来自固定 32 题，每题采样 16 次，计入答案和格式奖励。下表在 405 道留出题上每题采样 16 次，平均正确率按 6,480 个回答计算，多数投票按 405 道题计算。

| 检查点 | 平均正确率 | 多数投票正确率 | 平均回答 tokens |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 55.73% | 63.21% | 2,859 |
| PPO 101 | 67.65% | 73.58% | 3,438 |
| GRPO 101 | 68.94% | 72.59% | 2,900 |
| GRPO 303 | **72.35%** | 75.06% | 8,192 |
| CGE-GRPO 100 | 71.77% | **76.30%** | 3,159 |
| CGE-GRPO 200 | 70.97% | 73.83% | 3,236 |

相较 GRPO 303，CGE-GRPO 100 的平均回答长度减少 **61.44%**，平均正确率低 **0.57 个百分点**。两支训练步数不同。表中长度由保存的回答文本用同一分词器重新计算，图中长度直接取训练日志。

<a id="agentic"></a>
## 2. 交互任务 · ScienceWorld easy

从 SFT 第 20 步开始，在 3,592 个训练变体上做 GRPO。固定 89 个开发集变体进行监测，每个变体运行一次。第 425 步达到本次监测的最高成功率 **64.04%**，训练结束于第 449 步。

![交互训练的批次得分、验证成功率、原始环境分和每回合无效动作。虚线标出第 425 步。](scienceworld.svg)

[逐步记录](scienceworld.csv) · [独立整集评测](scienceworld-evaluation.csv)

| 模型 | 划分 | 回合数 | 成功率 | 环境平均分 |
| --- | --- | ---: | ---: | ---: |
| SFT 20 | test | 1,819 | 13.80% | 22.71 |
| GRPO 425 | test | 1,819 | **69.93%** | **55.86** |
| GRPO 425 | dev | 1,796 | 79.34% | 67.83 |

此处的起点已经过 SFT。第 425 步的完整 dev 结果出自训练阶段的独立评测。下方融合对照另做了一次评测，同一专家得到 79.12% 和 67.41 分，两份记录分别保留。

<a id="joint"></a>
## 3. 混合 GRPO 与融合对照

混合训练运行 509 步，每步 32 个任务，每个任务采样 4 次。固定监测包含 32 道 SciKnowEval 题和 89 个 ScienceWorld 变体，每条只运行一次。图中右下角直接报告选择题正确率。

![混合 GRPO 的训练批次得分、ScienceWorld 验证成功率和环境分，以及 SciKnowEval 验证正确率。](joint.svg)

[混合训练逐步记录](joint.csv) · [全部 13 组开发集结果，含线性融合及多教师 OPD](development.csv)

下表统一使用 404 道 SciKnowEval 开发题（每题 16 次采样）和 1,796 个 ScienceWorld easy 开发变体。

| 模型 | SciKnowEval 平均正确率 | World 成功率 | World 环境平均分 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 55.83% | 23.05% | 6.91 |
| 推理专家 · CGE-GRPO 100 | 72.73% | 17.15% | 4.53 |
| 交互专家 · GRPO 425 | 54.44% | **79.12%** | **67.41** |
| 双专家等权平均 | 69.23% | 74.22% | 59.68 |
| 双专家 TIES | 72.40% | 77.56% | 66.11 |
| 混合 GRPO 509 | 69.07% | 75.72% | 60.21 |
| 星河 · 二次 TIES | **73.21%** | 77.78% | 62.29 |

与第一次 TIES 相比，二次融合的推理正确率和交互成功率略高，ScienceWorld 环境平均分下降。成功率和环境平均分应分别报告。

<a id="reproduce"></a>
## 4. 数据与复现

五组训练记录共覆盖 **1,562 个训练步和 105 次验证**。CSV 的比例用 0–1 表示，空值表示该步未记录该项。第 0 步仅有初始验证。ScienceWorld 在完整断点 100 上恢复，原进程的 101–107 步由恢复后的同号记录替代。混合训练按 1–200、201–400、401–509 顺序拼接。

| CSV 字段 | 含义 |
| --- | --- |
| `train_score` | 训练批次的 `critic/score/mean`，受批次组成和奖励设计影响 |
| `response_length` | 训练日志的 `response_length/mean`，多轮轨迹长度与助手动作长度口径不同 |
| `ske_reward` / `ske_accuracy` | 专项训练的验证奖励 / 混合训练的验证正确率 |
| `world_success` / `world_score` | 交互成功率 / 模拟器原始平均分 |
| `world_steps` / `world_invalid_actions` / `world_assistant_tokens` | 每回合平均步数、无效动作数和助手词元数 |

在仓库根目录运行以下命令，使用公开数据重建结果表和曲线。绘图使用 Matplotlib 3.10.6。

```bash
python3 experiments/rl/scripts/build_rl_archive.py
python3 experiments/rl/scripts/render_rl_curves.py
```

[来源清单](sources.json)记录日志名、SHA-256、选取范围及补充评测汇总。[实验快照](../../data/training-experiments.json)保留各次开发集评测来源、采样配置与分词器哈希。原始日志、题目、回答和权重未随本目录发布。

如有原始实验目录及相同分词器，可安装 `tokenizers`，使用[提取脚本](scripts/extract_rl.py)重建公开的聚合记录。

```bash
python3 experiments/rl/scripts/extract_rl.py "$EXPERIMENT_ROOT" "$TOKENIZER_JSON" > /tmp/xinghe-rl.json
python3 experiments/rl/scripts/build_rl_archive.py /tmp/xinghe-rl.json
python3 experiments/rl/scripts/render_rl_curves.py
```
