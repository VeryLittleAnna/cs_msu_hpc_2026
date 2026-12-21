#!/bin/bash
#SBATCH --job-name=wave_cpu
#SBATCH --partition=high
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:05:00
#SBATCH --output=wave-cpu.%j.out
#SBATCH --error=wave-cpu.%j.err

set -e
cd "$SLURM_SUBMIT_DIR"
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
unset GOMP_CPU_AFFINITY

args=(--n 11 --steps 5 --dt 0.001 --lx 1 --ly 1 --lz 1 --mode check)
./wave_serial "${args[@]}"
OMP_NUM_THREADS=2 ./wave_openmp "${args[@]}" --threads 2
OMP_NUM_THREADS=1 mpiexec -launcher fork -bind-to core -n 2 ./wave_mpi "${args[@]}"
OMP_NUM_THREADS=2 mpiexec -launcher fork -bind-to core:2 -n 2 ./wave_mpi_openmp "${args[@]}" --threads 2
