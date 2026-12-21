#!/bin/bash
set -euo pipefail

if [[ $1 == run ]]; then
    shift
    version=$1 n=$2 length=$3 ranks=$4 threads=$5 steps=$6 dt=$7 repeats=$8
    cd "${LS_SUBCWD:-${SLURM_SUBMIT_DIR:-$PWD}}"
    export LC_ALL=C OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$threads"
    unset GOMP_CPU_AFFINITY OMP_PLACES OMP_PROC_BIND
    if [[ -n ${LSB_JOBID:-} ]]; then
        set +u
        if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
        module load SpectrumMPI
        set -u
        export OMPI_CXX=g++
        launcher=(mpiexec -n "$ranks")
    else
        export OMP_PLACES=cores OMP_PROC_BIND=close
        launcher=(mpiexec -launcher fork -bind-to "core:$threads" -n "$ranks")
    fi

    args=(--n "$n" --steps "$steps" --dt "$dt" --lx "$length" --ly "$length" --lz "$length" --mode bench)
    command=( "./wave_$version" "${args[@]}" )
    case $version in
        openmp) command+=(--threads "$threads") ;;
        mpi) command=("${launcher[@]}" "${command[@]}") ;;
        mpi_openmp)
            command=("${launcher[@]}" "${command[@]}" --threads "$threads")
            timings=$(mktemp -d "$PWD/rank-times.XXXXXX")
            trap 'rm -f -- "$timings"/repeat.*.txt; rmdir -- "$timings"' EXIT
            ;;
    esac
    hostname
    for ((repeat=1; repeat<=repeats; repeat++)); do
        printf 'repeat=%s\n' "$repeat"
        if [[ $version == mpi_openmp ]]; then
            export WAVE_RANK_TIMING_PREFIX="$timings/repeat.$repeat"
        fi
        "${command[@]}"
        if [[ $version == mpi_openmp ]]; then
            for ((rank=0; rank<ranks; rank++)); do
                cat "$WAVE_RANK_TIMING_PREFIX.$rank.txt"
            done
        fi
    done
    exit
fi

cd "$(dirname "$0")/.."
cluster=$1
export LC_ALL=C
set +u
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
case $cluster in
    Polus)
        module load SpectrumMPI
        export OMPI_CC=gcc OMPI_CXX=g++
        ;;
    Starlink)
        module load mpi/mpich/4.3.0
        export MPICH_CXX=g++
        ;;
    *) exit 2 ;;
esac
set -u
make -B wave_serial wave_openmp wave_mpi wave_mpi_openmp
logs=$(mktemp -d "$PWD/bench-cpu.XXXXXX")
printf 'Журналы: %s\n' "$logs"
# Common settings for both clusters. The loops below set n, domain, steps and dt.
repeats=5
pi=3.141592653589793

submit() {
    local version=$1 ranks=$2 threads=$3 host=$4
    local suffix=${5:-} label
    local job placement memory
    label="$version-n$n-L$domain-p$ranks-t$threads-k$steps$suffix"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$label" "$version" "$n" "$length" "$ranks" "$threads" \
        "$steps" "$dt" "$repeats" "$host" >> "$logs/matrix.tsv"

    job=(bash benchmarks/cpu.sh run "$version" "$n" "$length" "$ranks" "$threads" "$steps" "$dt" "$repeats")
    if [[ $cluster == Polus ]]; then
        placement=(-m "$host-ib.bmc.hpc.cs.msu.ru" -R 'span[hosts=1]')
        if (( ranks == 32 )); then placement=(-R 'span[ptile=16]'); fi
        bsub -K -q short -W 00:15 -n "$ranks" "${placement[@]}" \
            -R "affinity[core($threads):cpubind=thread]" \
            -o "$logs/$label.%J.out" -e "$logs/$label.%J.err" "${job[@]}" </dev/null
    else
        memory=8G
        if (( n == 1024 )); then memory=32G; fi
        sbatch --wait --partition=high --nodelist="$host" --nodes=1 --ntasks=1 \
            --cpus-per-task="$((ranks * threads))" --hint=nomultithread --time=00:15:00 \
            --mem="$memory" --output="$logs/$label.%j.out" --error="$logs/$label.%j.err" \
            benchmarks/cpu.sh run "$version" "$n" "$length" "$ranks" "$threads" "$steps" "$dt" "$repeats" </dev/null
    fi
}

# Each configuration is written as ranks:threads.
series() {
    local version=$1 host=$2 pair
    shift 2
    for pair in "$@"; do
        submit "$version" "${pair%:*}" "${pair#*:}" "$host"
    done
}

steps=20
if [[ $cluster == Starlink ]]; then
    for n in 128 256 512 1024; do
        dt=0.001
        if (( n == 1024 )); then dt=0.0005; fi
        for domain in 1 pi; do
            length=1
            if [[ $domain == pi ]]; then length=$pi; fi

            submit serial 1 1 pg6 -openmp
            submit serial 1 1 pg6 -mpi
            if (( n != 1024 )); then submit serial 1 1 pg6 -hybrid; fi

            for threads in 1 2 4 6 8 10 12 16 32 48; do
                submit openmp 1 "$threads" pg6
            done
            for ranks in 2 4 6 8 12 16 24 32; do
                submit mpi "$ranks" 1 pg6
            done
            for ranks in 1 2 4 8; do
                for threads in 2 4; do
                    submit mpi_openmp "$ranks" "$threads" pg6
                done
            done
        done
    done
    exit
fi

for n in 128 256 512 850; do
    dt=0.001
    if (( n == 850 )); then dt=0.0005; fi
    for domain in 1 pi; do
        length=1
        if [[ $domain == pi ]]; then length=$pi; fi
        if (( n == 850 )); then
            submit serial 1 1 polus-c3
            series openmp polus-c3 1:2 1:4 1:8
            series mpi polus-c3 16:1
            series mpi polus-c4 2:1 4:1 8:1
            series mpi_openmp polus-c3 2:4 4:4 8:2
            series mpi_openmp polus-c4 4:2
            if [[ $domain == 1 ]]; then
                series mpi_openmp polus-c2 2:2
            else
                series mpi_openmp polus-c3 2:2
            fi
            continue
        fi

        submit serial 1 1 polus-c3 -openmp
        serial_host=polus-c3
        if [[ $n:$domain == 512:pi ]]; then serial_host=polus-c4; fi
        submit serial 1 1 "$serial_host" -mpi-hybrid
        for threads in 1 2 4 6 8 10 12 16; do
            submit openmp 1 "$threads" polus-c3
        done

        # Pure MPI. The placement for 32 ranks uses two nodes, 16 ranks each.
        series mpi polus-c2 4:1 6:1
        series mpi polus-c4 1:1 16:1
        case "$n:$domain" in
            128:*)
                series mpi polus-c2 18:1
                series mpi polus-c3 2:1 8:1
                series mpi polus-c4 12:1 32:1
                ;;
            256:1)
                series mpi polus-c2 18:1 32:1
                series mpi polus-c3 2:1 8:1
                series mpi polus-c4 12:1
                ;;
            256:pi)
                series mpi polus-c2 18:1
                series mpi polus-c3 8:1 32:1
                series mpi polus-c4 2:1 12:1
                ;;
            512:1)
                series mpi polus-c2 18:1 32:1
                series mpi polus-c3 8:1
                series mpi polus-c4 2:1 12:1
                ;;
            512:pi)
                series mpi polus-c2 8:1 32:1
                series mpi polus-c3 12:1 18:1
                series mpi polus-c4 2:1
                ;;
        esac

        # MPI + OpenMP.
        series mpi_openmp polus-c2 4:1 8:2
        series mpi_openmp polus-c3 2:1 4:4 8:1
        series mpi_openmp polus-c4 2:4 4:2
        case "$n:$domain" in
            128:1)
                series mpi_openmp polus-c2 1:4 2:2
                series mpi_openmp polus-c3 1:1 1:2
                ;;
            512:pi)
                series mpi_openmp polus-c3 2:2
                series mpi_openmp polus-c4 1:1 1:2 1:4
                ;;
            *)
                series mpi_openmp polus-c2 1:2
                series mpi_openmp polus-c3 2:2
                series mpi_openmp polus-c4 1:1 1:4
                ;;
        esac
    done
done

n=256
dt=0.001
steps=200
domain=1
length=1
series mpi polus-c2 4:1
series mpi polus-c4 2:1 8:1
series mpi_openmp polus-c2 2:4 4:4
series mpi_openmp polus-c3 8:2
series mpi_openmp polus-c4 2:2 4:2

domain=pi
length=$pi
series mpi polus-c4 2:1 4:1 8:1
series mpi_openmp polus-c2 2:2 2:4
series mpi_openmp polus-c3 4:4 8:2
series mpi_openmp polus-c4 4:2
