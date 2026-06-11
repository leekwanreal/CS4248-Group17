#!/bin/bash
#SBATCH --job-name=4248_training_job
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --gpus=h100-47
#SBATCH --constraint=xgpi
#SBATCH --time=02:00:00

srun python main.py
