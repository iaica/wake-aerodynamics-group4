#!/bin/bash
#BSUB -J compare_les_dwm_rec
#BSUB -q hpc
#BSUB -W 02:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "select[model == XeonGold6226R]"
#BSUB -o ./logs/compare_les_dwm_rec%J.out
#BSUB -e ./logs/compare_les_dwm_rec%J.err
#BSUB -B
#BSUB -N
#BSUB -n 1
#BSUB -R "span[hosts=1]"

# Submit from scripts/dwm (./logs must exist):  mkdir -p logs && bsub < submit_compare_les_dwm_rec.sh
# Run after the DWM (dwm_meandering_centre.py) and reconstruction (submit_les_reconstruction.sh) jobs, which write its inputs.

#Activate the conda environment
source ~/venv_hawc2/bin/activate

# Run the Python script with the specified arguments
PLOTS=/zhome/d6/f/230449/courses/wake_dynamics/project/plots
time python compare_les_dwm_rec.py --les-dir /work3/emlh/IgnacioJoey/flowdata --dwm-dir $PLOTS/dwm_meandering_centre --rec-dir $PLOTS/les_reconstruction --x-d 5 10 --out-dir $PLOTS/les_dwm_rec_comparison
