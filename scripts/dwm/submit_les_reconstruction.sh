#!/bin/bash
#BSUB -J les_reconstruction
#BSUB -q hpc
#BSUB -W 05:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "select[model == XeonGold6226R]"
#BSUB -o ./logs/les_reconstruction%J.out
#BSUB -e ./logs/les_reconstruction%J.err
#BSUB -B
#BSUB -N
#BSUB -n 1
#BSUB -R "span[hosts=1]"

# Submit from scripts/dwm (./logs must exist):  mkdir -p logs && bsub < submit_les_reconstruction.sh
# Run before scripts/hawc2/submit_make_hawc2_boxes.sh, which reads the rec_Flowpos_<xx>D.nc files.

#Activate the conda environment
source ~/venv_hawc2/bin/activate

# Run the Python script with the specified arguments
time python les_reconstruction.py --les-dir /work3/emlh/IgnacioJoey/flowdata --x-d 5 10 --out-dir /zhome/d6/f/230449/courses/wake_dynamics/project/plots/les_reconstruction
