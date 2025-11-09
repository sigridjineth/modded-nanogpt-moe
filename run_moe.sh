#!/bin/bash

# MASTER_ADDR 환경 변수를 localhost로 명시적으로 설정합니다.
export MASTER_ADDR='localhost'

# MASTER_PORT도 명시적으로 설정합니다.
# 다른 프로세스가 사용하지 않을 만한 새로운 포트 번호로 바꿔서 시도하는 것이 좋습니다.
export MASTER_PORT=29500

# torchrun 명령어에 모든 분산 관련 인자를 직접 전달합니다.
# 이렇게 하면 torchrun이 추측할 여지를 없앱니다.

torchrun \
    --nproc_per_node=1 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train_gpt_moe.py --batch_size=4
