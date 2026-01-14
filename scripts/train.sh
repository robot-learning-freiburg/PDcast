#!/bin/bash
# ==============================================================================
# PDcast Training Script
# ==============================================================================
#
# Before running this script, please fill in the following placeholders:
#
# <CONDA_ENV>          - Name of your conda environment (e.g., pdcast)
# <GPU_IDS>            - Comma-separated list of GPU IDs to use (e.g., 0,1,2,3)
# <NUM_GPUS>           - Number of GPUs (should match the count in GPU_IDS)
# <MASTER_PORT>        - Port for distributed training (e.g., 22019)
# <RUN_NAME>           - Name for this training run (e.g., pdcast_kitti360_exp1)
# <PROJECT_ROOT>       - Absolute path to project root directory
# <CONFIG_FILE>        - Config filename in cfg/ directory (e.g., pdcast_kitti360.yaml)
#
# ==============================================================================

source ~/.bashrc
python_env="<CONDA_ENV>"

conda activate $python_env;

CUDA_VISIBLE_DEVICES="<GPU_IDS>" \
OMP_NUM_THREADS=1 \
torchrun --nproc_per_node=<NUM_GPUS> --master_addr=127.0.0.1 \
                            --master_port=<MASTER_PORT> train.py \
                            --mode=train \
                            --run_name='<RUN_NAME>' \
                            --project_root_dir="<PROJECT_ROOT>" \
                            --filename_defaults_config=default_config.py \
                            --comment="Train PDcast." \
                            --filename_config=<CONFIG_FILE> \
