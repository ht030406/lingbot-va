# LingBot-VA Huawei Ascend NPU Post-Training Migration

[中文版](ASCEND_NPU_MIGRATION_ZH.md)

## Result and scope

The LIBERO post-training path has been migrated and validated on eight Huawei
Ascend 910 devices. The acceptance run loaded the full checkpoint, used FSDP2
over HCCL, and completed 10 consecutive optimizer steps with finite losses and
gradient norms.

This is intentionally the minimum complete **post-training** migration. The
inference server in `wan_va/wan_va_server.py` still contains CUDA-specific
device and cache calls and is outside this acceptance scope.

## Validated environment

| Component | Validated value |
| --- | --- |
| OS Python | Python 3.10.20, conda env `lingbotva` |
| Hardware | 8 x Ascend 910, physical device IDs 8-15 |
| Driver / npu-smi | 25.5.0.b050 |
| CANN | 9.0.0 (`/usr/local/Ascend/cann-9.0.0`) |
| PyTorch | `2.9.0+cpu` |
| torch_npu | `2.9.0.post2` |
| diffusers | `0.39.0` |
| transformers | `4.55.2` |
| accelerate | `1.11.0` |
| NumPy / SciPy | `2.2.6` / `1.15.3` |
| PyArrow | `25.0.0` |

`torch==2.9.0+cpu` is the expected version string for the PyTorch package paired
with this `torch_npu` wheel; it does not mean that training ran on CPU.

### Packages changed during this migration

The base environment already contained PyTorch, torch_npu, diffusers,
transformers, LeRobot, SciPy, and the other model dependencies. The following
commands were run during migration:

```bash
conda run -n lingbotva python -m pip install datasets==3.6.0
conda run -n lingbotva python -m pip install accelerate==1.11.0
conda run -n lingbotva python -m pip install \
  jsonlines==4.0.0 av==16.0.1 torchvision==0.24.0 --no-deps
conda run -n lingbotva python -m pip uninstall -y torchvision
```

`torchvision==0.24.0` was removed because its generic manylinux extension could
not register `torchvision::nms` against the Ascend PyTorch build. The training
pipeline consumes precomputed latents and does not need torchvision. `datasets`,
PyAV, and jsonlines were installed while diagnosing the original LeRobot import
chain; the final local reader only requires PyArrow. For a clean environment,
install the matching Ascend PyTorch/torch_npu wheels and then run:

```bash
pip install -r requirements-ascend.txt
```

Do not install CUDA FlashAttention in the Ascend environment. The import is now
optional and NPU training uses `torch_npu.npu_fusion_attention`.

## Code changes

| Area | Files | Change and reason |
| --- | --- | --- |
| Device and distributed runtime | `wan_va/distributed/util.py`, `wan_va/train.py` | Added `auto/npu/cuda` selection, `npu:{local_rank}`, HCCL initialization, generic synchronize/cache calls, and CLI overrides. |
| Training attention | `wan_va/modules/model.py` | Added `NPUAttnFunc` using Ascend fused attention. FlashAttention is optional. |
| RoPE | `wan_va/modules/model.py` | Uses real cos/sin rotation on NPU because complex tensors and FP64 rotation are not supported reliably by Ascend kernels. CUDA behavior is unchanged. |
| Optimizer | `wan_va/train.py` | Uses standard single-tensor AdamW on NPU. `NpuFusedAdamW` calls `get_npu_format` on FSDP2 DTensors, for which torch_npu 2.9 has no sharding rule. |
| Data loading | `wan_va/dataset/lerobot_latent_dataset.py` | Replaced eager full-LeRobot/video imports with a local LeRobot v2.1 metadata and PyArrow action reader. Latents and text embeddings are loaded on CPU explicitly. |
| Optional services | `wan_va/train.py`, `wan_va/utils/__init__.py` | WandB and websocket server imports are lazy, so offline training does not require service-only packages. |
| Reproduction | `script/run_va_posttrain_npu_smoke.sh`, `requirements-ascend.txt` | Added a deterministic 10-step entry with path overrides and persistent torchrun logs. |

## Attention equivalence

Training still concatenates noisy video, clean video history, noisy action, and
clean action history. `NPUAttnFunc` constructs the same block-causal rules as
the original FlexAttention mask:

- clean query to clean key: key frame is not later than query frame;
- noisy query to clean key: key frame is strictly earlier;
- noisy query to noisy key: key and query are in the same frame block;
- all edges must belong to the same sample and be within `window_size`.

Valid tokens are stably reordered by sample, frame, and noise/clean type. The
self-attention mask uses Ascend mask semantics (`True` means blocked) with
`sparse_mode=0` and conservative local-band bounds. Cross-attention uses
`sparse_mode=1`; each sample only attends its own 512 text tokens. Padding tokens
are excluded from the fused call and restored as zero outputs before residual
processing. `tests/test_training_attention_mask.py` checks these rules on CPU.

## Data and model used

```text
model:     /workspace/lingbot-va/model/master
dataset:   /data/libero_10/0.0.0/libero_10_0.0.0_lerobot_part_0
empty emb: /data/lingbotva/robotwin-clean-and-aug-lerobot/empty_emb.pt
```

The LIBERO directory contains 500 episodes, two latent camera streams, and
episode parquet files. A checked sample had these post-processed shapes:

```text
latents      [48, 97, 8, 16] bfloat16
text_emb     [512, 4096]      bfloat16
actions      [30, 97, 4, 1]   float32
actions_mask [30, 97, 4, 1]   bool
```

LIBERO did not include an `empty_emb.pt`; the validated smoke config therefore
points to the existing `[512, 4096]` bfloat16 empty embedding in the RoboTwin
dataset. Its shape and dtype match the LIBERO text embeddings, and it is only
selected by CFG dropout.

## Reproduction

Check the device allocation first. On the validation host, devices 0-7 were in
use and devices 8-15 were free:

```bash
npu-smi info
conda activate lingbotva
cd /workspace/lingbot-va
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
NGPU=8 NUM_STEPS=10 MASTER_PORT=29635 \
  SAVE_ROOT=/workspace/lingbot-va/train_out/libero_npu_10step_final \
  bash script/run_va_posttrain_npu_smoke.sh
```

On a host where devices 0-7 are free, set `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
or omit it when all visible devices may be used. The script defaults to one
microbatch per optimizer step, no DataLoader subprocesses, one dataset init
worker, WandB disabled, and no checkpoint save before step 200. Logs are written
under `${SAVE_ROOT}/logs`.

The scripts default `HCCL_NPU_SOCKET_PORT_RANGE=auto`, allowing the operating
system to allocate NPU-side HCCL ports dynamically instead of contending for
the default port `16666`. This is separate from torchrun's `MASTER_PORT`: the
former controls NPU-side HCCL sockets, while the latter controls process
rendezvous. A dedicated range can also be selected before launch:

```bash
export HCCL_NPU_SOCKET_PORT_RANGE=16670-16689
```

For normal training rather than smoke validation, use the generic entry:

The generic script now defaults to `libero_train`, so it can also be invoked
without `CONFIG_NAME`. The important options remain explicit below for an
auditable reproduction. The script changes to the repository root itself and
therefore also supports invocation by absolute path from another directory.

```bash
DEVICE_TYPE=npu NGPU=8 CONFIG_NAME=libero_train \
  bash script/run_va_posttrain.sh \
  --pretrained-model-path /workspace/lingbot-va/model/master \
  --dataset-path /data/libero_10/0.0.0/libero_10_0.0.0_lerobot_part_0 \
  --empty-emb-path /data/lingbotva/robotwin-clean-and-aug-lerobot/empty_emb.pt
```

`robotwin_train` enables WandB and its original dataset path is the placeholder
`/path/to/your/dataset`. That configuration requires a real path and complete
WandB dependencies; add `--disable-wandb` for an offline run.

Training output is written under `SAVE_ROOT` (the repository's `train_out`
directory by default):

- `metrics.jsonl` records rank-0 video loss, action loss, maximum losses,
  gradient norm, and learning rate for every optimizer step;
- `logs/` contains persistent stdout/stderr from every torchrun rank;
- `checkpoints/checkpoint_step_<N>/` contains model checkpoints. LIBERO uses
  `save_interval=200`, so a 10-step smoke run does not create a checkpoint.

## Validation evidence

The reduced one-layer model first completed an NPU forward/backward with finite
gradients. A full 8-card one-step probe then completed model loading, FSDP2
sharding, forward/backward, gradient clipping, and AdamW update.

The final acceptance run completed all optimizer steps 0 through 9 in 78 seconds.
The rank-0 log is under
`train_out/libero_npu_10step_final/logs/*/attempt_0/0/stderr.log`.

| Step | Video loss | Action loss | Grad norm | LR |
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

Run the local checks with:

```bash
conda run -n lingbotva python -m unittest tests/test_training_attention_mask.py
conda run -n lingbotva python -m compileall -q wan_va
bash -n script/run_va_posttrain.sh script/run_va_posttrain_npu_smoke.sh
```

## Known warnings and limits

- The checkpoint reports unused `patch_embedding.weight/bias`; the active model
  uses `patch_embedding_mlp`, and this warning also precedes optimizer setup.
- torch_npu may warn that a tensor is created in base format during random noise
  and backward. The 10-step run completed with finite values.
- `save_interval=200`, so the 10-step acceptance run intentionally creates no
  checkpoint. It verifies training continuity, not checkpoint serialization.
- Generic `torchvision` and CUDA `flash-attn` are intentionally absent from the
  Ascend training dependency set.
