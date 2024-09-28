#!/bin/bash
# Initialize conda for bash
conda env create -f environment.yml

conda init
source ~/.bashrc

# Activate the conda environment
conda activate maml

# # Start an interactive bash session
exec bash