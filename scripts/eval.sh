#!/bin/bash
# ==============================================================================
# PDcast Evaluation Script
# ==============================================================================
#
# Before running this script, please fill in the following placeholders:
#
# <CONDA_ENV>          - Name of your conda environment (e.g., pdcast)
# <GPU_ID>             - Single GPU ID to use for evaluation (e.g., 0)
# <MASTER_PORT>        - Port for distributed evaluation (e.g., 22019)
# <RUN_NAME>           - Name for this evaluation run (e.g., pdcast_eval)
# <PROJECT_ROOT>       - Absolute path to project root directory
# <CONFIG_FILE>        - Config filename in cfg/ directory (e.g., pdcast_kitti360.yaml)
# <CHECKPOINT_PATH>    - Absolute path to model checkpoint file (.pth)
#
# ==============================================================================

source ~/.bashrc
python_env="<CONDA_ENV>"

conda activate $python_env;

CUDA_VISIBLE_DEVICES="<GPU_ID>" \
OMP_NUM_THREADS=1 \
torchrun --nproc_per_node=1 --master_addr=127.0.0.1 \
                            --master_port=<MASTER_PORT> train.py \
                            --mode=test \
                            --run_name='<RUN_NAME>' \
                            --project_root_dir="<PROJECT_ROOT>" \
                            --filename_defaults_config=default_config.py \
                            --comment="Evaluate PDcast." \
                            --filename_config=<CONFIG_FILE> \
                            --eval \
                            --no_wandb \
                            --resume="<CHECKPOINT_PATH>" \
