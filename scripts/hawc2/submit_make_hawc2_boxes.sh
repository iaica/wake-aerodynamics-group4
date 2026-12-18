#!/bin/bash
#BSUB -J make_hawc2_boxes
#BSUB -q hpc
#BSUB -W 05:00
#BSUB -R "rusage[mem=5GB]"
#BSUB -R "select[model == XeonGold6226R]"
#BSUB -o ./logs/make_hawc2_boxes%J.out
#BSUB -e ./logs/make_hawc2_boxes%J.err
#BSUB -B
#BSUB -N
#BSUB -n 1
#BSUB -R "span[hosts=1]"

#Activate the conda environment
source ~/venv_hawc2/bin/activate

# Run the Python script with the specified arguments
time python make_hawc2_boxes.py --les-dir /work3/emlh/IgnacioJoey/flowdata --dwm-dir /zhome/d6/f/230449/courses/wake_dynamics/project/plots/dwm_meandering_centre --rec-dir /zhome/d6/f/230449/courses/wake_dynamics/project/plots/les_reconstruction --x-d 05 10 --out-dir /work3/ighca/wake_aerodynamics_course
