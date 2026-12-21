#include "common.h"
#include "mpi_domain.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <omp.h>

namespace {

// Called only by the initializing thread, including inside omp master.
// Abort immediately: other ranks may already be waiting in a collective.
void abort_parallel_failure(int rank) {
    try { throw; }
    catch (const std::exception& e) { std::cerr << "Rank " << rank << ": " << e.what() << '\n'; }
    catch (...) { std::cerr << "Rank " << rank << ": unknown solver failure\n"; }
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

double laplacian(const std::vector<double>& u, std::size_t q, const MpiBlock& b, const Grid& g) {
    const double center = u[q];
    const std::size_t sx = b.stride[0], sy = b.stride[1];
    return g.cx*(u[q-sx] - 2*center + u[q+sx])
         + g.cy*(u[q-sy] - 2*center + u[q+sy])
         + g.cz*(u[q-1] - 2*center + u[q+1]);
}

std::string rank_directory(const Params& p, int rank) {
    std::ostringstream name;
    name << p.output << "/rank_" << std::setfill('0') << std::setw(4) << rank;
    return name.str();
}

struct RankOutput {
    std::string path;
    std::vector<int> samples[3];
};

RankOutput init_rank_output(const Params& p, const MpiBlock& b, int rank) {
    RankOutput out;
    out.path = rank_directory(p, rank);
    if (mkdir(out.path.c_str(), 0777) != 0)
        throw std::runtime_error("Cannot create " + out.path);
    for (int axis = 0; axis < 3; ++axis) {
        const int offset = (p.sample_stride - b.origin[axis] % p.sample_stride) % p.sample_stride;
        for (long long i = offset; i < b.count[axis]; i += p.sample_stride)
            out.samples[axis].push_back(static_cast<int>(i)+1);
    }
    return out;
}

void write_rank_layer(const RankOutput& out, const Params& p, const Grid& g, const MpiBlock& b,
                      const Fields& f, int step) {
    const char* prefixes[] = {"field_", "error_", "relative_error_", "change_", "residual_"};
    const int kinds = step < 2 ? 3 + step : 5;
    const auto& u = step == 0 ? f.cur : f.next;
    const double time_factor = std::cos(g.omega * (step*p.dt));
    std::vector<double> row(out.samples[2].size());
    for (int kind = 0; kind < kinds; ++kind) {
        std::ofstream file(out.path + "/" + prefixes[kind] + std::to_string(step) + ".bin",
                           std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        if (!row.empty()) {
            for (int i : out.samples[0]) for (int j : out.samples[1]) {
                const double exact_xy = f.sin_x[i] * f.sin_y[j] * time_factor;
                std::size_t index = 0;
                for (int k : out.samples[2]) {
                    const std::size_t q = i*b.stride[0] + j*b.stride[1] + k;
                    const double exact = exact_xy * f.sin_z[k];
                    double value = u[q];
                    if (kind == 1) value -= exact;
                    if (kind == 2) value = std::abs(exact) <= 1e-12 ? 0.0 : std::abs(value-exact)/std::abs(exact);
                    if (kind == 3) value -= f.cur[q];
                    if (kind == 4)
                        value = (u[q] - 2*f.cur[q] + f.prev[q] - laplacian(f.cur, q, b, g)) / (p.dt*p.dt);
                    row[index++] = value;
                }
                file.write(reinterpret_cast<const char*>(row.data()),
                           static_cast<std::streamsize>(row.size()*sizeof(double)));
            }
        }
        file.close();
    }
}

void write_layout(const Params& p, const MpiBlock& b, int ranks) {
    std::ofstream file(p.output + "/rank_layout.json");
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "{\"dims\":[" << b.dims[0] << ',' << b.dims[1] << ',' << b.dims[2] << "],\"blocks\":[\n";
    for (int rank = 0; rank < ranks; ++rank) {
        int coords[3];
        MPI_Cart_coords(b.comm, rank, 3, coords);
        file << (rank ? ",\n" : "") << "{\"rank\":" << rank << ",\"origin\":[";
        for (int axis = 0; axis < 3; ++axis) {
            const int z = axis == 2;
            if (axis) file << ',';
            file << mpi_part_begin(p.n-z, b.dims[axis], coords[axis])+z;
        }
        file << "],\"count\":[";
        for (int axis = 0; axis < 3; ++axis) {
            if (axis) file << ',';
            file << mpi_part_size(p.n-(axis == 2), b.dims[axis], coords[axis]);
        }
        file << "]}";
    }
    file << "\n]}\n";
    file.close();
}

void run(const Params& p, const Grid& g, const MpiBlock& b, int rank,
         std::vector<Diagnostics>& history, Timings& timing, MpiPhaseTimes& phases, int& actual_threads) {
    Fields f;
    f.prev.resize(b.size); f.cur.resize(b.size); f.next.resize(b.size);
    f.sin_x.resize(static_cast<std::size_t>(b.count[0])+1);
    f.sin_y.resize(static_cast<std::size_t>(b.count[1])+1);
    f.sin_z.resize(static_cast<std::size_t>(b.count[2])+1);
    MpiHalo halo = allocate_halo(b);
    Output out;
    RankOutput rank_out;
    const bool exporting = p.mode == "export", detailed = p.mode != "bench";
    if (exporting) {
        if (rank == 0) init_output(out, p, g, true);
        MPI_Barrier(b.comm);
        rank_out = init_rank_output(p, b, rank);
    }

    const auto solve_start = timer_now();
    const double pi = std::acos(-1.0), inv_dt2 = 1.0 / (p.dt*p.dt);
    std::vector<double>* tables[] = {&f.sin_x, &f.sin_y, &f.sin_z};
    for (int axis = 0; axis < 3; ++axis)
        for (int i = 1; i <= b.count[axis]; ++i) {
            const double frequency = axis == 2 ? pi : 2*pi;
            (*tables[axis])[i] = std::sin(frequency * (b.origin[axis]+i-1) / g.n);
        }
    #pragma omp parallel for num_threads(p.threads) collapse(2) schedule(static)
    for (int i = 1; i <= b.count[0]; ++i)
        for (int j = 1; j <= b.count[1]; ++j) {
            const double xy = f.sin_x[i] * f.sin_y[j];
            const std::size_t row = i*b.stride[0] + j*b.stride[1];
            for (int k = 1; k <= b.count[2]; ++k) f.cur[row+k] = xy * f.sin_z[k];
        }
    timing.init_seconds = seconds_since(solve_start);
    if (exporting) {
        write_rank_layer(rank_out, p, g, b, f, 0);
        if (rank == 0) write_diagnostics(out, p, history[0], "field_0.bin");
    }

    const auto steps_start = timer_now();
    double error = 0, change = 0, residual = 0, sumdiff = 0;
    timespec update_start = {};
    #pragma omp parallel num_threads(p.threads)
    {
        #pragma omp master
        {
            actual_threads = omp_get_num_threads();
            if (actual_threads != p.threads) {
                std::cerr << "Rank " << rank << ": requested thread count is unavailable\n";
                MPI_Abort(MPI_COMM_WORLD, 1);
                std::abort();
            }
        }
        for (int step = 1; step <= p.steps; ++step) {
            #pragma omp master
            {
                try {
                    exchange_halo(f.cur, b, halo, phases);
                    if (detailed) error = change = residual = sumdiff = 0;
                    update_start = timer_now();
                } catch (...) { abort_parallel_failure(rank); }
            }
            // master has no implicit barrier: publish the received halo.
            #pragma omp barrier
            const double base = step == 1 ? 1.0 : 2.0;
            const double previous_factor = step == 1 ? 0.0 : 1.0;
            const double lap_factor = step == 1 ? 0.5 : 1.0;
            #pragma omp for collapse(2) schedule(static)
            for (int i = 1; i <= b.count[0]; ++i)
                for (int j = 1; j <= b.count[1]; ++j) {
                    const std::size_t row = i*b.stride[0] + j*b.stride[1];
                    for (int k = 1; k <= b.count[2]; ++k) {
                        const std::size_t q = row+k;
                        f.next[q] = base*f.cur[q] - previous_factor*f.prev[q] + lap_factor*laplacian(f.cur, q, b, g);
                    }
                }
            #pragma omp master
            {
                try { phases.update += seconds_since(update_start); }
                catch (...) { abort_parallel_failure(rank); }
            }
            if (detailed) {
                const double time_factor = std::cos(g.omega*(step*p.dt));
                #pragma omp for collapse(2) schedule(static) reduction(max:error,change,residual) reduction(+:sumdiff)
                for (int i = 1; i <= b.count[0]; ++i)
                    for (int j = 1; j <= b.count[1]; ++j) {
                        const double exact_xy = f.sin_x[i] * f.sin_y[j] * time_factor;
                        const std::size_t row = i*b.stride[0] + j*b.stride[1];
                        for (int k = 1; k <= b.count[2]; ++k) {
                            const std::size_t q = row+k;
                            const double diff = f.next[q] - f.cur[q];
                            sumdiff += diff*diff;
                            error = std::max(error, std::abs(f.next[q] - exact_xy*f.sin_z[k]));
                            change = std::max(change, std::abs(diff));
                            if (step > 1)
                                residual = std::max(residual, std::abs(
                                    (f.next[q] - 2*f.cur[q] + f.prev[q] - laplacian(f.cur, q, b, g))*inv_dt2));
                        }
                    }
            }
            #pragma omp master
            {
                try {
                    if (detailed) {
                        const double maximum[] = {error, change, residual};
                        double global[3] = {}, global_sum = 0;
                        MPI_Reduce(maximum, global, 3, MPI_DOUBLE, MPI_MAX, 0, b.comm);
                        MPI_Reduce(&sumdiff, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, b.comm);
                        const bool snapshot = exporting && (step % p.export_every == 0 || step == p.steps);
                        if (snapshot) write_rank_layer(rank_out, p, g, b, f, step);
                        if (rank == 0) {
                            history[step] = {step, global[0], global[1], std::sqrt(global_sum/g.active), global[2]};
                            if (exporting)
                                write_diagnostics(out, p, history[step], snapshot ? "field_" + std::to_string(step) + ".bin" : "");
                        }
                    }
                    f.prev.swap(f.cur);
                    f.cur.swap(f.next);
                } catch (...) { abort_parallel_failure(rank); }
            }
            // Finish diagnostics/export and swaps before the next halo exchange.
            #pragma omp barrier
        }
    }
    const auto end = timer_now();
    timing.solve_seconds = elapsed_seconds(solve_start, end);
    timing.steps_seconds = elapsed_seconds(steps_start, end);
    if (exporting && rank == 0) out.csv.close();
}
} // namespace

int main(int argc, char** argv) {
    const auto total_start = timer_now();
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) return 1;
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI_THREAD_FUNNELED support is required\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    omp_set_dynamic(0);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    bool active = true;
    try {
        Params p;
        int proceed = rank == 0 ? parse_args(argc, argv, p, true) : 0;
        MPI_Bcast(&proceed, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!proceed) {
            MPI_Finalize();
            return 0;
        }
        if (rank != 0) parse_args(argc, argv, p, true);
        Grid g = make_grid(p);
        MpiBlock block = make_mpi_block(p.n);
        std::vector<Diagnostics> history;
        if (rank == 0 && p.mode != "bench") history.resize(static_cast<std::size_t>(p.steps)+1);
        Timings timing = {};
        MpiPhaseTimes phases;
        int actual_threads = 1;
        run(p, g, block, rank, history, timing, phases, actual_threads);
        const double intervals[] = {timing.init_seconds, timing.solve_seconds, timing.steps_seconds};
        double maxima[3] = {};
        MPI_Reduce(intervals, maxima, 3, MPI_DOUBLE, MPI_MAX, 0, block.comm);
        const unsigned long long local_size = block.size;
        unsigned long long allocated = 0;
        MPI_Reduce(&local_size, &allocated, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, block.comm);
        if (rank == 0 && p.mode == "export") write_layout(p, block, ranks);
        MPI_Comm_free(&block.comm);
        MPI_Finalize();
        active = false;
        timing.total_seconds = seconds_since(total_start);
        if (rank == 0) {
            timing.init_seconds = maxima[0];
            timing.solve_seconds = maxima[1];
            timing.steps_seconds = maxima[2];
            g.size = static_cast<std::size_t>(allocated);
            print_result(p, g, "mpi_openmp", actual_threads, timing, history, ranks);
        }
        // MPI is finalized: write one file per rank, then let the launcher
        // append these files after mpiexec exits. No rank can interleave stdout.
        const char* configured_prefix = std::getenv("WAVE_RANK_TIMING_PREFIX");
        const std::string prefix = configured_prefix ? configured_prefix : "wave-rank-time";
        std::ostringstream filename;
        filename << prefix << "." << rank << ".txt";
        std::ofstream rank_output(filename.str().c_str());
        rank_output << std::fixed << std::setprecision(9) << "rank=" << rank
                    << " rank_total_seconds=" << timing.total_seconds
                    << " pack_seconds=" << phases.pack << " sendrecv_seconds=" << phases.exchange
                    << " unpack_seconds=" << phases.unpack << " update_seconds=" << phases.update
                    << " rank_total_scope=after_mpi_finalize\n";
        rank_output.close();
        if (!rank_output) throw std::runtime_error("Cannot write rank timing file: " + filename.str());
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        if (active) MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
