# LingBot-VA 华为昇腾 NPU 后训练迁移说明

[English](ASCEND_NPU_MIGRATION.md)

## 迁移结果与范围

LIBERO 后训练流程已经完成华为昇腾 NPU 迁移，并在 8 张 Ascend 910 上通过验证。
验收运行加载了完整模型权重，使用基于 HCCL 的 FSDP2，连续完成了 10 个优化器
step，loss 和梯度范数均为有限值。

本次迁移范围是最小但完整的**后训练**流程。推理服务
`wan_va/wan_va_server.py` 中仍有 CUDA 专用的设备和缓存调用，不在本次验收范围内。

## 已验证环境

| 组件 | 已验证版本或配置 |
| --- | --- |
| Python | Python 3.10.20，conda 环境 `lingbotva` |
| 硬件 | 8 x Ascend 910，物理设备编号 8-15 |
| 驱动 / npu-smi | 25.5.0.b050 |
| CANN | 9.0.0（`/usr/local/Ascend/cann-9.0.0`） |
| PyTorch | `2.9.0+cpu` |
| torch_npu | `2.9.0.post2` |
| diffusers | `0.39.0` |
| transformers | `4.55.2` |
| accelerate | `1.11.0` |
| NumPy / SciPy | `2.2.6` / `1.15.3` |
| PyArrow | `25.0.0` |

`torch==2.9.0+cpu` 是与当前 `torch_npu` wheel 配套的 PyTorch 包版本标识，
不表示训练实际运行在 CPU 上。

### 迁移过程中变更的依赖包

基础环境中已经包含 PyTorch、torch_npu、diffusers、transformers、LeRobot、
SciPy 和其他模型依赖。迁移过程中执行过以下命令：

```bash
conda run -n lingbotva python -m pip install datasets==3.6.0
conda run -n lingbotva python -m pip install accelerate==1.11.0
conda run -n lingbotva python -m pip install \
  jsonlines==4.0.0 av==16.0.1 torchvision==0.24.0 --no-deps
conda run -n lingbotva python -m pip uninstall -y torchvision
```

已卸载 `torchvision==0.24.0`，原因是其通用 manylinux 扩展无法在昇腾版 PyTorch
中注册 `torchvision::nms`。训练流程读取预先计算好的 latent，不依赖 torchvision。
`datasets`、PyAV 和 jsonlines 是排查原始 LeRobot 导入链时安装的；最终采用的本地
数据读取器只额外依赖 PyArrow。对于干净环境，先安装版本匹配的昇腾 PyTorch 和
torch_npu wheel，再执行：

```bash
pip install -r requirements-ascend.txt
```

昇腾环境中不要安装 CUDA FlashAttention。当前代码已将其改为可选导入，NPU 训练
使用 `torch_npu.npu_fusion_attention`。

## 代码变更

| 范围 | 文件 | 变更及原因 |
| --- | --- | --- |
| 设备与分布式运行时 | `wan_va/distributed/util.py`、`wan_va/train.py` | 增加 `auto/npu/cuda` 设备选择、`npu:{local_rank}` 绑定、HCCL 初始化、通用同步与缓存操作，以及命令行覆盖参数。 |
| 训练注意力 | `wan_va/modules/model.py` | 新增基于昇腾融合注意力的 `NPUAttnFunc`，并将 FlashAttention 改为可选依赖。 |
| RoPE | `wan_va/modules/model.py` | NPU 路径使用实数 cos/sin 旋转，因为昇腾算子不能可靠支持复数张量和 FP64 旋转；CUDA 行为保持不变。 |
| 优化器 | `wan_va/train.py` | NPU 使用标准单张量 AdamW。`NpuFusedAdamW` 会对 FSDP2 DTensor 调用 `get_npu_format`，而 torch_npu 2.9 尚未提供对应的分片规则。 |
| 数据加载 | `wan_va/dataset/lerobot_latent_dataset.py` | 用本地 LeRobot v2.1 元数据解析和 PyArrow action 读取器替换完整 LeRobot/视频模块的提前导入；latent 和文本 embedding 显式加载到 CPU。 |
| 可选服务 | `wan_va/train.py`、`wan_va/utils/__init__.py` | WandB 和 websocket 服务改为延迟导入，因此离线训练不需要仅供服务使用的依赖。 |
| 复现入口 | `script/run_va_posttrain_npu_smoke.sh`、`requirements-ascend.txt` | 新增确定性的 10 step 运行入口、路径覆盖参数和持久化 torchrun 日志。 |

## 注意力语义等价性

训练仍然会拼接带噪视频、干净视频历史、带噪动作和干净动作历史。
`NPUAttnFunc` 构造了与原 FlexAttention mask 相同的 block-causal 规则：

- 干净 query 到干净 key：key 所在帧不能晚于 query 所在帧；
- 带噪 query 到干净 key：key 所在帧必须严格早于 query 所在帧；
- 带噪 query 到带噪 key：key 和 query 必须位于同一个帧块；
- 所有连接必须属于同一个样本，并且位于 `window_size` 范围内。

有效 token 按样本、帧以及带噪/干净类型进行稳定重排。self-attention mask 使用昇腾
mask 语义（`True` 表示屏蔽），设置 `sparse_mode=0`，并使用保守的局部带宽边界。
cross-attention 使用 `sparse_mode=1`，每个样本只能关注自己的 512 个文本 token。
padding token 不参与融合注意力计算，并在进入残差处理前恢复为全零输出。
`tests/test_training_attention_mask.py` 会在 CPU 上检查上述规则。

## 验证使用的数据与模型

```text
模型：         /workspace/lingbot-va/model/master
数据集：       /data/libero_10/0.0.0/libero_10_0.0.0_lerobot_part_0
空文本嵌入：   /data/lingbotva/robotwin-clean-and-aug-lerobot/empty_emb.pt
```

LIBERO 目录包含 500 个 episode、两路相机 latent 和 episode parquet 文件。抽样检查
得到以下预处理后形状：

```text
latents      [48, 97, 8, 16] bfloat16
text_emb     [512, 4096]      bfloat16
actions      [30, 97, 4, 1]   float32
actions_mask [30, 97, 4, 1]   bool
```

LIBERO 目录中没有 `empty_emb.pt`，因此已验证的 smoke 配置使用 RoboTwin 数据集中
现有的 `[512, 4096]` bfloat16 空文本 embedding。其形状和 dtype 与 LIBERO 文本
embedding 一致，并且只会在 CFG dropout 命中时使用。

## 复现步骤

首先检查 NPU 占用情况。在验证机器上，设备 0-7 已被占用，设备 8-15 空闲：

```bash
npu-smi info
conda activate lingbotva
cd /workspace/lingbot-va
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
NGPU=8 NUM_STEPS=10 MASTER_PORT=29635 \
  SAVE_ROOT=/workspace/lingbot-va/train_out/libero_npu_10step_final \
  bash script/run_va_posttrain_npu_smoke.sh
```

如果机器上的设备 0-7 空闲，可设置
`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`；如果所有可见设备都能使用，也可以
不设置该变量。脚本默认每个优化器 step 使用一个 microbatch，不创建 DataLoader
子进程，使用一个数据集初始化 worker，禁用 WandB，并且在 step 200 之前不保存
checkpoint。日志写入 `${SAVE_ROOT}/logs`。

脚本默认设置 `HCCL_NPU_SOCKET_PORT_RANGE=auto`，让操作系统动态分配 NPU 侧 HCCL
端口，避免多个任务争用默认端口 `16666`。该变量与 torchrun 的 `MASTER_PORT`
用途不同；前者控制 NPU 侧 HCCL socket，后者控制进程 rendezvous。也可以在启动前
显式指定独立端口范围，例如：

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=16670-16689
```

执行正常训练而不是 smoke 验证时，使用通用入口：

通用脚本当前默认使用 `libero_train`，因此也可以直接运行；下面显式写出关键参数，
便于审查和复现。脚本会自动切换到仓库根目录，所以支持使用绝对路径从其他目录启动。

```bash
DEVICE_TYPE=npu NGPU=8 CONFIG_NAME=libero_train \
  bash script/run_va_posttrain.sh \
  --pretrained-model-path /workspace/lingbot-va/model/master \
  --dataset-path /data/libero_10/0.0.0/libero_10_0.0.0_lerobot_part_0 \
  --empty-emb-path /data/lingbotva/robotwin-clean-and-aug-lerobot/empty_emb.pt
```

`robotwin_train` 会启用 WandB，且仓库原始配置中的数据路径是
`/path/to/your/dataset`。使用该配置时必须提供真实路径，并安装完整 WandB 依赖；
离线运行可添加 `--disable-wandb`。

训练输出默认写入 `SAVE_ROOT`（未设置时为仓库下的 `train_out`）：

- `metrics.jsonl`：rank 0 每个优化器 step 的视频 loss、动作 loss、最大 loss、
  梯度范数和学习率；
- `logs/`：torchrun 各 rank 的 stdout/stderr；
- `checkpoints/checkpoint_step_<N>/`：模型 checkpoint。LIBERO 默认
  `save_interval=200`，因此 10 step smoke 不生成 checkpoint。

## 验证证据

首先使用缩减为一层的模型完成了 NPU forward/backward，确认梯度为有限值。随后，
完整的 8 卡单 step 探测完成了模型加载、FSDP2 分片、forward/backward、梯度裁剪和
AdamW 参数更新。

最终验收运行在 78 秒内完成了优化器 step 0 到 step 9。rank 0 日志位于：
`train_out/libero_npu_10step_final/logs/*/attempt_0/0/stderr.log`。

| Step | 视频 loss | 动作 loss | 梯度范数 | 学习率 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1531 | 0.4855 | 2.09 | 1.00e-6 |
| 1 | 0.1650 | 0.4910 | 1.82 | 2.00e-6 |
| 2 | 0.1541 | 0.4050 | 1.79 | 3.00e-6 |
| 3 | 0.1513 | 0.4053 | 1.53 | 4.00e-6 |
| 4 | 0.1422 | 0.4296 | 1.73 | 5.00e-6 |
| 5 | 0.1591 | 0.4052 | 1.62 | 6.00e-6 |
| 6 | 0.1500 | 0.4264 | 1.64 | 7.00e-6 |
| 7 | 0.1899 | 0.2690 | 0.76 | 8.00e-6 |
| 8 | 0.1579 | 0.2321 | 0.63 | 9.00e-6 |
| 9 | 0.1803 | 0.2360 | 0.74 | 1.00e-5 |

执行以下本地检查：

```bash
conda run -n lingbotva python -m unittest tests/test_training_attention_mask.py
conda run -n lingbotva python -m compileall -q wan_va
bash -n script/run_va_posttrain.sh script/run_va_posttrain_npu_smoke.sh
```

## 已知警告与限制

- 加载 checkpoint 时会报告未使用的 `patch_embedding.weight/bias`；当前模型实际使用
  `patch_embedding_mlp`，并且该警告在优化器初始化之前就会出现。
- torch_npu 在随机噪声和 backward 阶段可能提示张量以 base format 创建。10 step
  运行中的所有数值均为有限值，并已正常结束。
- `save_interval=200`，因此 10 step 验收运行不会生成 checkpoint。这次验收验证的是
  训练连续运行能力，不是 checkpoint 序列化。
- 昇腾训练依赖中有意不包含通用 `torchvision` 和 CUDA `flash-attn`。
