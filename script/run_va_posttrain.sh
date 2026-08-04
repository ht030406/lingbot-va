#!/usr/bin/bash

set -euo pipefail
set -x

umask 007

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/.." && pwd)
cd "${REPO_ROOT}"

NGPU=${NGPU:-"8"}
MASTER_PORT=${MASTER_PORT:-"29501"}
PORT=${PORT:-"1106"}
LOG_RANK=${LOG_RANK:-"0"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29510"}
CONFIG_NAME=${CONFIG_NAME:-"libero_train"} # libero_train, robotwin_train
DEVICE_TYPE=${DEVICE_TYPE:-"auto"} # auto, npu, cuda
SAVE_ROOT=${SAVE_ROOT:-"./train_out"}
LOG_DIR=${LOG_DIR:-"${SAVE_ROOT}/logs"}

overrides=""
if [ $# -ne 0 ]; then
    overrides="$*"
fi

## node setting
num_gpu=${NGPU}
master_port=${MASTER_PORT}
log_rank=${LOG_RANK}
torchft_lighthouse=${TORCHFT_LIGHTHOUSE}
config_name=${CONFIG_NAME}

## cmd setting
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
if [ "${DEVICE_TYPE}" != "cuda" ]; then
    export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
fi
mkdir -p "${LOG_DIR}"
TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nproc_per_node=${num_gpu} \
    --local-ranks-filter=${log_rank} \
    --master_port ${master_port} \
    --log-dir="${LOG_DIR}" \
    --tee 3 \
    -m wan_va.train --config-name ${config_name} --device-type ${DEVICE_TYPE} \
    --save-root="${SAVE_ROOT}" $overrides
