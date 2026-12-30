# 复现 Xinghe-X1-4B

[返回首页](../README_zh.md) · [English](training.md) · [训练曲线](../experiments/rl/) · [评测协议](evaluation.md)

![训练与融合流程](training.svg)

[混合 GRPO Step 509](https://huggingface.co/fishsure/Qwen3.5-4B-science-mixed-grpo) 和两位专家均已公开。复现发布权重可以直接在 CPU 上完成。若只需使用星河，请[下载发布版](../README_zh.md#快速开始)。

## 只用 CPU 复现发布权重

在仓库根目录执行以下命令。建议使用 Linux、Python 3.12 和独立环境，预留至少 60 GB 磁盘空间。无需训练数据、昇腾卡或 veRL。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'huggingface-hub>=1.5,<2' 'safetensors>=0.6'
python train.py rebuild
```

程序按[固定版本](../models.lock.json)下载 Qwen3.5-4B、SciKnowEval 专家、ScienceWorld 专家和混合 GRPO Step 509，执行两次 TIES。最后核验 `models/xinghe-rebuilt/` 中五个权重分片的 SHA-256。可先运行 `python train.py rebuild --dry-run` 预览。请使用新的工作目录，避免输出冲突。

## 先看流程

在仓库根目录运行。预览只需要 Python，不下载模型或启动训练。

```bash
git clone https://github.com/AgentR1/Xinghe.git
cd Xinghe
python train.py run --dry-run
```

## 训练环境

参考配置为 Linux、Python 3.12、Java、单机 8 张 64 GiB 昇腾 910。请准备独立环境，先安装相互匹配的 CANN、PyTorch、torch-npu、vLLM 和 vLLM-Ascend。以下命令安装训练所需的其他 Python 包和 veRL 补丁。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m pip install -r requirements-training.txt
bash scripts/setup_verl.sh
python train.py check
npu-smi info
```

[安装脚本](../scripts/setup_verl.sh)使用独立目录 `.deps/verl`，核对 [veRL 0.9.0 的提交](https://github.com/verl-project/verl/tree/483b8a009ba3a97563edee3a19887e4862b8094a)，应用四个补丁并安装。可用 `VERL_DIR` 指定另一份干净的检出。只检查和应用补丁时可加 `--patch-only`。

`check` 检查 Python 依赖、补丁、Java、设备可见性并显示剩余磁盘空间。启动前仍需确认八卡可用。请为多份 FSDP 断点、优化器、导出权重和两轮融合预留空间。单个融合模型约 9 GB。

**环境版本参考**　当前项目机器使用 PyTorch `2.10.0+cpu` 搭配 torch-npu `2.10.0.post4`，vLLM `0.23.0+empty` 搭配 vLLM-Ascend `0.23.1.dev17+g04a4549f9`。这是本机环境快照，包含开发构建。请优先使用兼容的昇腾镜像。机器上的 TransferQueue 为 `0.1.11.dev0`，仓库依赖采用 veRL 0.9.0 指定的公开版 `0.1.8`。这套公开依赖的完整八卡重训尚未验证。

## 选择一条训练路线

**路线 A · 复用两位专家**。自动下载固定版本的基座和两位专家，生成混训数据，独立训练混合任务模型，导出 Step 509 后执行两次 TIES。

```bash
python train.py run --use-experts
```

**路线 B · 完整训练**。从原始 Qwen3.5-4B 开始，依次完成下表中的五个训练阶段，自动导出选定检查点并融合。

```bash
python train.py run
```

| 阶段 | 起点 | 训练步数 | 导出步数 |
| :--- | :--- | ---: | ---: |
| grpo | Qwen，SciKnowEval 推理训练 | 101 | 101 |
| cge | grpo，组内相对长度奖励 | 200 | 100 |
| sft | Qwen，ScienceWorld 示范 | 20 | 20 |
| world | sft，ScienceWorld 在线交互 | 449 | 425 |
| joint | Qwen，两领域混训 | 509 | 509 |

训练日志在 `logs/`，断点在 `checkpoints/`。第一轮融合输出到 `models/specialists-ties/`，**最终模型在 `models/xinghe-rebuilt/`**。已有输出会阻止重复写入。

### 分阶段执行

```bash
python train.py run --use-experts --stop-after prepare
python train.py run --use-experts --start-at joint
```

`--start-at` 从指定阶段开始，要求之前的输入已经存在。它不会恢复某一步的优化器状态。若已有 FSDP 断点而只需导出，请参阅[手动操作](training.md#specialist-training)。每次实验建议使用独立工作目录。

## 只检查数据

无需加速卡。第一条路线下的 `prepare` 仅生成强化学习数据和混训顺序。

```bash
python -m pip install -r requirements.txt
python train.py prepare --use-experts
```

如需核对 SFT，请在 Java 可用的环境中执行 `python train.py prepare`。它还会加载 Qwen 分词器，下载官方示范并按[历史编号](../data/splits/scienceworld_sft.json)回放。检查 `data/processed/scienceworld_gold_sft/manifest.json` 中的样本数、动作和对话校验结果。

| 数据 | 训练 | 训练时监测 | 最终评测 |
| :--- | ---: | ---: | ---: |
| SciKnowEval L3 | 3,234 | 32 | 405 |
| ScienceWorld easy | 3,592 | 89 | 1,819 |
| ScienceWorld SFT | 187 | 25 | — |
| 混合任务 | 16,288 次输入 | 121 | 分领域评测 |

SFT 使用早期的简短提示词和未简化的模拟器。在线 GRPO 使用 easy 模式和可执行动作提示。混训时每步 32 个输入、每个输入采样 4 次，共访问科学问答 12,883 次、交互任务 3,405 次。

## 已有混训权重，只做 CPU 融合

安装 PyTorch 和 `requirements.txt` 中的包后，下载基座与两位专家。将最后一行的路径替换为混训 Step 509 的 Hugging Face 导出目录。

```bash
python scripts/download.py Qwen/Qwen3.5-4B
python scripts/download.py fishsure/Qwen3.5-4B-sciknoweval-expert
python scripts/download.py fishsure/Qwen3.5-4B-scienceworld-expert
python train.py merge --use-experts --joint /path/to/joint-hf
```

[基座准备脚本](../scripts/prepare_joint_base.py)检查词表和聊天模板，处理已知的 7 个音频特殊标记，关闭 MTP 辅助预测头。它只复制参考导出的配置和分词器，在独立目录中链接原始 Qwen 权重。请保留基座目录。两个阶段均以该基座为参考，TIES 保留比例为 0.2，缩放系数为 1。

使用原始检查点回放两次融合时，最终五个分片的 SHA-256 均与发布版一致。可用[参考哈希](../data/merge-reference.json)核对两次融合的 `ties_manifest.json`。从头训练会受到采样和环境差异影响。

## 评测自己训练的模型

在推理环境启动模型服务。

```bash
vllm serve models/xinghe-rebuilt --served-model-name xinghe --max-model-len 16384
```

另开终端，在仓库根目录执行。若只做过融合，先用第一条命令准备问答留出集。

```bash
python scripts/prepare_sciknoweval_pilot.py
python evaluate.py sciknoweval --tokenizer models/xinghe-rebuilt --out runs/rebuilt-qa.jsonl
python evaluate.py scienceworld --tokenizer models/xinghe-rebuilt --out runs/rebuilt-world.jsonl
```

先检查流程时可在评测命令中添加 `--limit 2`。完整评测请使用新的输出文件名，确认汇总文件中的 `full_split` 为真。

## 如何判断复现到哪一步

- 数据准备会核对问答题号、环境任务划分和混训顺序。SFT 按原始编号回放，缺少样本会停止。模拟器可能改变物品排列、观察值或任务结束时刻，脚本会记录对话和动作校验结果。
- 检查融合产物是否与发布文件完全相同，可执行 `python scripts/download.py --verify-rebuild models/xinghe-rebuilt`。这条命令只读取本地文件。
- 独立重训时应使用完整评测集比较成绩。若想定位某个阶段的差异，可参考[逐阶段命令](training.md#manual-steps)和[训练曲线](../experiments/rl/)。
