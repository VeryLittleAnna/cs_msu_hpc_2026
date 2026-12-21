#!/bin/bash
#BSUB -J wave_cuda_bench
#BSUB -q short
#BSUB -W 00:15
#BSUB -m polus-c3-ib.bmc.hpc.cs.msu.ru
#BSUB -n 2
#BSUB -gpu "num=2:mode=shared:j_exclusive=yes"
#BSUB -R "span[hosts=1] affinity[core(1):cpubind=thread]"
#BSUB -o wave-cuda-bench.%J.out
#BSUB -e wave-cuda-bench.%J.err

set -e
if [[ -z ${LSB_JOBID:-} ]]; then
    exec bsub < "$0"
fi
cd "$LS_SUBCWD"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load SpectrumMPI
export LC_ALL=C OMPI_CC=gcc OMPI_CXX=g++ OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE

logs="$PWD/bench-cuda.$LSB_JOBID"
mkdir "$logs"
trap 'rm -f -- "$logs"/wave_mpi_cuda.sm35 "$logs"/wave_mpi_cuda.sm60' EXIT
for arch in 35 60; do
    make -B ARCH="sm_$arch" HOST_COMP=mpicc wave_mpi_cuda
    cp wave_mpi_cuda "$logs/wave_mpi_cuda.sm$arch"
done
hostname
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

bench() {
    local n=$1 dt=$2 steps=$3 length=$4 arch=$5 repeats=$6
    shift 6
    local args=(--n "$n" --steps "$steps" --dt "$dt" --lx "$length" --ly "$length" --lz "$length" --mode bench)
    local label="n$n-k$steps-L$length-sm$arch"
    local ranks overlap repeat
    for ranks in "$@"; do
        for overlap in off on; do
            mpiexec -gpu -n "$ranks" "$logs/wave_mpi_cuda.sm$arch" "${args[@]}" --overlap "$overlap" \
                > "$logs/warmup-$label-p$ranks-$overlap.out"
            for ((repeat=1; repeat<=repeats; repeat++)); do
                mpiexec -gpu -n "$ranks" "$logs/wave_mpi_cuda.sm$arch" "${args[@]}" --overlap "$overlap" \
                    > "$logs/bench-$label-p$ranks-$overlap-repeat$repeat.out"
            done
        done
    done
}

for n in 256 512 850; do
    dt=0.001
    if (( n == 850 )); then dt=0.0005; fi
    bench "$n" "$dt" 20 1 35 5 1 2
    bench "$n" "$dt" 20 3.141592653589793 60 3 1 2
done
bench 256 0.001 200 1 60 3 1 2
bench 850 0.0005 200 1 60 3 1 2
for steps in 20 200; do
    bench 1024 0.0005 "$steps" 1 60 3 2
done
