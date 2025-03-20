#!/bin/bash

# Get number of GPUs using nvidia-smi (or adjust based on your system)
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo "Found $GPU_COUNT CUDA devices"

# Loop through each device
for i in $(seq 0 $((GPU_COUNT-1))); do
    echo "Cleaning PyKeops for GPU $i"
    CUDA_VISIBLE_DEVICES=$i CPATH=$CONDA_PREFIX/include python -c "import pykeops; pykeops.clean_pykeops()"
done

echo "PyKeops compilation completed for all devices"