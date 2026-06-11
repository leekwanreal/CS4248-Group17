# Fine-Tuning 

This directory contains the scripts and batch job specifications for training our models.

## How to run jobs on the SoC Compute Cluster

To run fine-tuning jobs on the SoC compute cluster using the `batch` folder, follow these steps:

1. **Download the batch folder**: Download the `batch` folder to your local machine (if not already local).
2. **Add the relevant script**: Copy your target `.py` fine-tuning file (e.g., `qwen_0.8b_finetune.py` or one of the baseline scripts) into the `batch` folder.
3. **Update the Slurm configuration**: Open `slurm_job.sh` and update the `.py` file name inside to match the script you just added.
4. **Upload to the cluster**: Upload the entire `batch` folder to the SoC compute cluster.
5. **Run the training script**: Connect to the cluster, navigate to the uploaded `batch` folder, and execute the following command:
   ```bash
   ./training.sh
   ```
