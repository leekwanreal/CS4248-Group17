#!/bin/bash

# Remove old virtual environment and logs
rm -rf venv/
rm -f slurm-*.out

# Recreate the virtual environment explicitly to avoid pip "externally-managed-environment" error
python3 -m venv venv

# Activate and install requirements
source venv/bin/activate
pip install -r requirements.txt

# Submit the SLURM job
sbatch slurm_job.sh

# Show queue for the user
squeue -u $USER

# Tip: To monitor your logs manually after submission, run:
# tail -f slurm-*.out