# LAMBDA Post-Training

面向 **Qwen3.5-9B 数据分析智能体**的三阶段训练代码。目标是让智能体接收数据文件后，自主探索、调用工具、验证分析结果，最后交付可读的 PDF 报告。

| 阶段 | 训练信号 | 入口 |
| --- | --- | --- |
| 1 · 全参数 SFT | 专家轨迹中指定的助手输出，可用 PriFT 调整每个 token 的权重 | [train_sft.py](train_sft.py) |
| 2 · On-policy SDFT | 学生自己采样动作，读取专家提示的教师提供词表概率分布 | [train_sdft.py](train_sdft.py) |
| 3 · GRPO | 同一任务的多条轨迹相互比较，用报告偏好模型或规则打分 | [train_grpo.py](train_grpo.py) |

**当前验证范围**　全参 SFT 和 SDFT 是新增的审阅版实现。此前的 PriFT 实验使用 LoRA，历史结果不能当作全参版本的成绩。已进行离线单元测试、微型 Qwen3.5 前反向检查和 CPU 双进程梯度同步检查。完整的 9B 多机训练和三阶段串联仍待验证。

## 先在 CPU 上检查代码

首次获取代码时执行以下命令。已有本地副本可直接进入仓库根目录。

```bash
git clone https://github.com/AMA-CMFAI/LAMBDA-post-training.git
cd LAMBDA-post-training
```

以下检查只需 Python 3.11、PyTorch 和 NumPy，无需 GPU、训练数据、服务账号或模型文件。

```bash
python -B -m unittest -v test_training
python -B prift.py
```

[单元测试](test_training.py)覆盖监督位置、主数据与回放权重、两种 KL 方向、教师更新、过期轨迹拒收和 PDF 计分。[prift.py](prift.py) 还会对照完整序列计算，验证稀疏监督的损失和梯度。

## 训练环境

| 用途 | 需要准备 |
| --- | --- |
| 训练进程 | Linux、Python 3.11、CUDA、支持 FSDP2 的 PyTorch、支持 Qwen3.5 的 Transformers、NumPy、safetensors。默认使用 SDPA |
| 采样进程 | vLLM、私有 LAMBDA 后端与技能、可执行 Python 和 LaTeX 的隔离环境。调度服务需要 FastAPI、Uvicorn、HTTPX、OpenAI SDK 和 cryptography |
| GRPO 和评分 | verl 的 `trainer.ppo.core_algos`、Poppler。偏好模型服务另需匹配检查点的 ms-swift 环境、Pillow、FastAPI、Pydantic 和 Uvicorn |
| 可选监控 | SwanLab 由独立进程读取本地数值日志，见下方命令 |

模型、数据、私有后端、服务密钥和运行日志均由部署环境提供。请将它们保存在 Git 跟踪范围之外。下面的命令以单机 8 卡为例，变量由运行环境提供。多机进程需要读到相同的数据和输出路径。SFT 和 SDFT 在多卡下使用 FSDP2，参数计算使用 BF16，梯度归约使用 FP32。

在已分配的 GPU 上，可用 [tools/preflight.sh](tools/preflight.sh) 检查硬件和通信。`inventory` 检查 8 卡拓扑及 P2P，`single` 测试单机 8 卡。双机测试在两台机器上分别设置相同的 `MASTER_ADDR` 和 `MASTER_PORT`，将 `NODE_RANK` 分别设为 `0` 和 `1`，然后同时执行 `bash tools/preflight.sh dual`。

## 1 · 全参数 SFT

`MODEL_DIR` 指向本地完整的 `Qwen/Qwen3.5-9B` Hugging Face 目录，包含分词器和聊天模板。`SFT_PACK` 指向已预处理的训练包。原始轨迹 ZIP 需要先完成分词、监督区间标注、先验计算和排程。

```text
$SFT_PACK/
├── SHA256SUMS
├── report.json
├── train.json          # 主数据的序列位置和监督区间
├── replay.json         # 通用能力回放数据
├── schedule16.json
├── schedule32.json
├── cache/              # 每条轨迹的 uint32 token ID
└── priors/             # 每个监督位置的 Prob 和 Mass 权重
```

[加载器](sft_data.py)检查文件摘要、token 边界、标签与先验对齐。默认固定到已核验的训练包版本。换包时，将独立核验的 `SHA256SUMS` 摘要作为校验命令第二个参数，并在训练时通过 `--manifest-sha256` 传入同一摘要。保留 Python 断言检查。

```bash
python sft_data.py "$SFT_PACK"

torchrun --standalone --nproc-per-node=8 train_sft.py \
  --model "$MODEL_DIR" --data "$SFT_PACK" --output "$SFT_OUT" \
  --width 16 --objective prift-prob --lr "$SFT_LR"
```

- **哪些 token 参与损失**　每个监督区间为 `[a, b)`，用位置 `a−1` 到 `b−2` 的隐藏状态预测目标 token。历史、用户输入和工具返回作为上下文。助手产生的工具调用可参与监督。
- **怎样加权**　`ce` 给每个目标相同的初始权重。`prift-prob` 使用冻结参考模型给目标 token 的概率。`prift-mass` 将概率严格低于目标的词表项概率相加，再加上目标自身概率，总和至少为 0.5 时权重为 1，否则为 0。每步主数据和回放数据的总权重按 95% 和 5% 分配。
- **何时更新**　`--width 16` 与 `--width 32` 二选一。每份排程有 16 个逻辑分组，8 个进程时每个进程负责两组。完成一个全局批次后更新一次。`--loss-chunk` 只控制分块计算词表损失的位置数，保留原序列上下文。
- **导出与选模**　`SFT_LR` 是需要事先校准的峰值学习率。进度按累计监督 token 计算，默认前 5% 预热，随后余弦下降到峰值的 10%。脚本在排程的 `eval_after` 和末步导出 `step-XXXXXX/`，实际评估需单独运行。

[共享训练代码](training.py)将全部学生参数交给 AdamW。SFT 和 SDFT 当前输入为文本及工具轨迹，没有传入图像像素，未参与前向的视觉分支不会得到梯度。两阶段的 `--output` 都应指向尚不存在的新目录。导出的 HF 模型用于阶段交接，不含优化器和 EMA 教师状态。

## SDFT 和 GRPO 共用的采样服务

两阶段都需要让当前策略在 LAMBDA 中实际执行工具。请在受信网络中运行，提前创建 `run/`、`logs/` 和 `checkpoints/` 目录。每个实验使用独立的工作目录和策略版本号范围，避免同时发布同名快照。调度器每个任务接收 1 至 4 个文件名互异的 CSV 或 TSV，合计最多 30 MiB。

| 组件 | 配置要点 |
| --- | --- |
| [策略发布与推理](infra/cluster.py) | `DSARENA_HEAD_HOST` 指定发布节点，`DSARENA_ACTORS` 是主机地址到 GPU 编号列表的 JSON 映射。`head` 发布快照，`actor` 加载版本并启动 vLLM。将 `checkpoints/base` 和 actor 的 `--base` 指向本轮起始模型 |
| [采样调度](rollout/dispatcher.py) | `--actors` 指向私有 JSON 列表，每项提供 `base_url`、`model`、`parallel` 和 `groups`。下方示例使用 `--autonomous-exploration --one-trajectory-per-worker`，每项的 `parallel` 和 `groups` 均设为 1 |
| [LAMBDA 执行](rollout/worker.py) | 调度器启动 worker。用 `--lambda-root` 指向私有后端，按环境选择 OpenSandbox 或 Bubblewrap。简化自动探索提示通过 `--autonomous-prompt-profile concise` 启用 |
| 鉴权和就绪检查 | 私下配置 `run/actor.key`、`run/rollout.signing` 及匹配的调度端公钥。检查调度服务 `/health` 的在线 worker 数、请求并发模式和 actor 的 `/policy` 版本。只向受信服务提交表格和轨迹 |

```bash
python -m infra.cluster --help
python -m rollout.dispatcher --help
python -m rollout.worker --help
```

[采样记录](rollout/capture.py)关闭 thinking，保存每步真实的输入、助手动作及旧策略对数概率。[共享前缀](trainer/shared_prefix.py)仅在后一个输入完整包含前一段 token 前缀时合并计算，监督位置仍对应助手实际生成的动作。

## 2 · On-policy SDFT

将选定的 SFT 导出目录赋给 `SFT_CKPT`，将调度服务地址赋给 `LAMBDA_ROLLOUT_URL`。`SDFT_TASKS` 是私有 JSONL，每行含非空的 `data_paths` 文件路径列表与审核过的 `guidance` 文本，不带 `prompt`。可用 [sdft/candidates.py](sdft/candidates.py) 建立同题示范索引，提示需要另行筛选和编写。

```bash
torchrun --standalone --nproc-per-node=8 train_sdft.py \
  --model "$SFT_CKPT" --tasks "$SDFT_TASKS" --output "$SDFT_OUT" \
  --rollout "$LAMBDA_ROLLOUT_URL" --version-offset 200000 \
  --tasks-per-step 2 --samples 4 --direction forward --ema 0.99 --lr "$SDFT_LR"
```

每步先发布当前学生策略。学生只接收任务文件，自行采样。教师在相同历史的系统消息中额外读到指导，两侧对齐到学生已生成的同一动作前缀。令 $A$ 为本批所有有效助手动作的 token 位置。默认温度为 1，在这些位置计算完整词表的前向 KL，教师分布停止梯度。

$$
\mathcal{L}_{\mathrm{SDFT}} =
\frac{1}{|A|}\sum_{t\in A}
D_{\mathrm{KL}}\!\left(p_{\mathrm{teacher},t}\,\|\,q_{\mathrm{student},t}\right)
$$

`--direction reverse` 可交换 KL 方向。学生以固定学习率 `SDFT_LR` 更新，随后教师按指数滑动平均更新。当前实现不自动按奖励选择指导。版本不匹配、轨迹不完整或超出上下文上限时会报错。每步都会保留学生模型和私有采样分片，请预留磁盘空间。

## 3 · GRPO

下面的共享 GPU 配置要求 `GRPO_DATA/train.jsonl` 含 480 个训练任务，`GRPO_DATA/eval.jsonl` 含 20 个独立评估任务。每行包含 `id`、`dataset_id`、`data_paths`，不带 `prompt`。两个集合的 `dataset_id` 必须互斥。`POLICY_DIR` 指向选定的学生模型。

```bash
torchrun --standalone --nproc-per-node=8 train_grpo.py \
  --base "$POLICY_DIR" --data "$GRPO_DATA" --run-name "$RUN_NAME" \
  --rollout "$LAMBDA_ROLLOUT_URL" --policy-version-offset 300000 \
  --autonomous --shared-gpu-rollout --cpu-offload --one-trajectory-per-actor \
  --groups-per-step 8 --eval-every 5 --merge-prefixes --rule-based-reward
```

每批 8 个数据集，每题采样 4 条轨迹。verl 在同题内计算相对优势，32 条轨迹共同构成一次更新的批次。正、负优势轨迹都参与梯度计算，零优势轨迹跳过。整批优势全为零时跳过更新。按上述设置一轮共 60 批，每 5 批评估一次，每个评估任务采样 1 条轨迹。

| 评分模式 | 如何计算 |
| --- | --- |
| [规则奖励](reward/rule_based.py) | 任务完成、自然停止且 PDF 可读时得 1 分，再加字数、页数、图数、表数的对数增长奖励。四项权重依次为 0.30、0.15、0.35、0.20，参考值用于归一化，分数无上限。交付失败得 0 分 |
| [学习型奖励](reward/serve.py) | 独立服务用冻结的偏好模型评分，默认将整份报告的页面图像和正文一起输入。缺失 PDF 的轨迹默认取同组最低有效分减 1，整组均缺失时优势为零 |

使用学习型奖励时，先用 `python -m reward.serve --help` 核对服务配置。设置 `DSARENA_REWARD_TOKEN_FILE`，把上例中的 `--rule-based-reward` 换成 `--reward "$LAMBDA_REWARD_URL" --reward-checkpoint "$RM_CHECKPOINT"`。检查点标识应与评分服务返回的名称一致。

## 日志与恢复

- **SFT / SDFT**　输出目录下的 `metrics.jsonl` 保存损失、学习率、梯度范数、监督 token 数和显存峰值。若已登录 SwanLab，可在训练输出目录创建后另开进程执行下方命令。每次实验使用独立名称。
- **GRPO**　`runs/<run-name>/metrics.jsonl` 用 `phase` 区分训练和评估。`pdf_rate` 是有效报告比例，`words` 对全部轨迹求平均，`words_per_pdf` 只统计有效 PDF。页数、图数、表数也使用这两种分母。`report_reward` 只统计有效报告，`reward` 使用训练时的奖惩口径。学习型奖励的全缺失组不计入该均值。
- **恢复**　GRPO 的 [恢复逻辑](trainer/recovery.py) 从 `runs/<run-name>/restart/` 读取训练状态。仅有模型导出时恢复不了之前的优化器进度。[多机续训入口](resume_grpo_multinode.py) 依赖兼容的分片、策略版本和数据，每台机器都需要核对这些条件。

```bash
python tools/metrics.py "$SFT_OUT" --stream train --name "$RUN_NAME" --export online --watch
```
