#include "common.h"
#include "mpi_domain.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace {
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
    int kinds = 5;
    if (step < 2) kinds = 3 + step;
    const std::vector<double>* layer = &f.next;
    if (step == 0) layer = &f.cur;
    const auto& u = *layer;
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
                    if (kind == 2) {
                        if (std::abs(exact) <= 1e-12) {
                            value = 0.0;
                        } else {
                            value = std::abs(value-exact)/std::abs(exact);
                        }
                    }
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
        if (rank != 0) file << ",\n";
        file << "{\"rank\":" << rank << ",\"origin\":[";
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
         std::vector<Diagnostics>& history, Timings& timing, MpiPhaseTimes& phases) {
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
            double frequency = 2*pi;
            if (axis == 2) frequency = pi;
            (*tables[axis])[i] = std::sin(frequency * (b.origin[axis]+i-1) / g.n);
        }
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
    for (int step = 1; step <= p.steps; ++step) {
        exchange_halo(f.cur, b, halo, phases);
        double base = 2.0;
        double previous_factor = 1.0;
        double lap_factor = 1.0;
        if (step == 1) {
            base = 1.0;
            previous_factor = 0.0;
            lap_factor = 0.5;
        }
        const auto update_start = timer_now();
        for (int i = 1; i <= b.count[0]; ++i)
            for (int j = 1; j <= b.count[1]; ++j) {
                const std::size_t row = i*b.stride[0] + j*b.stride[1];
                for (int k = 1; k <= b.count[2]; ++k) {
                    const std::size_t q = row+k;
                    f.next[q] = base*f.cur[q] - previous_factor*f.prev[q] + lap_factor*laplacian(f.cur, q, b, g);
                }
            }
        phases.update += seconds_since(update_start);
        if (detailed) {
            double maximum[3] = {}, global[3] = {}, sumdiff = 0, global_sum = 0;
            const double time_factor = std::cos(g.omega*(step*p.dt));
            for (int i = 1; i <= b.count[0]; ++i)
                for (int j = 1; j <= b.count[1]; ++j) {
                    const double exact_xy = f.sin_x[i] * f.sin_y[j] * time_factor;
                    const std::size_t row = i*b.stride[0] + j*b.stride[1];
                    for (int k = 1; k <= b.count[2]; ++k) {
                        const std::size_t q = row + k;
                        const double diff = f.next[q] - f.cur[q];
                        sumdiff += diff*diff;
                        maximum[0] = std::max(maximum[0], std::abs(f.next[q] - exact_xy*f.sin_z[k]));
                        maximum[1] = std::max(maximum[1], std::abs(diff));
                        if (step > 1)
                            maximum[2] = std::max(maximum[2], std::abs(
                                (f.next[q] - 2*f.cur[q] + f.prev[q] - laplacian(f.cur, q, b, g))*inv_dt2));
                    }
                }
            MPI_Reduce(maximum, global, 3, MPI_DOUBLE, MPI_MAX, 0, b.comm);
            MPI_Reduce(&sumdiff, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, b.comm);
            const bool snapshot = exporting && (step % p.export_every == 0 || step == p.steps);
            if (snapshot) write_rank_layer(rank_out, p, g, b, f, step);
            if (rank == 0) {
                history[step] = {step, global[0], global[1], std::sqrt(global_sum/g.active), global[2]};
                if (exporting) {
                    std::string snapshot_name;
                    if (snapshot) snapshot_name = "field_" + std::to_string(step) + ".bin";
                    write_diagnostics(out, p, history[step], snapshot_name);
                }
            }
        }
        f.prev.swap(f.cur);
        f.cur.swap(f.next);
    }
    const auto end = timer_now();
    timing.solve_seconds = elapsed_seconds(solve_start, end);
    timing.steps_seconds = elapsed_seconds(steps_start, end);
    if (exporting && rank == 0) out.csv.close();
}
} // namespace

int main(int argc, char** argv) {
    const auto total_start = timer_now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    bool active = true;
    try {
        Params p;
        int proceed = 0;
        if (rank == 0) proceed = parse_args(argc, argv, p, false);
        MPI_Bcast(&proceed, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!proceed) {
            MPI_Finalize();
            return 0;
        }
        if (rank != 0) parse_args(argc, argv, p, false);
        Grid g = make_grid(p);
        MpiBlock block = make_mpi_block(p.n);
        std::vector<Diagnostics> history;
        if (rank == 0 && p.mode != "bench") history.resize(static_cast<std::size_t>(p.steps)+1);
        Timings timing = {};
        MpiPhaseTimes phases;
        run(p, g, block, rank, history, timing, phases);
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
            print_result(p, g, "mpi", 1, timing, history, ranks);
        }
        std::ostringstream line;
        line << std::fixed << std::setprecision(9) << "rank=" << rank
             << " rank_total_seconds=" << timing.total_seconds
             << " pack_seconds=" << phases.pack << " sendrecv_seconds=" << phases.exchange
             << " unpack_seconds=" << phases.unpack << " update_seconds=" << phases.update << '\n';
        std::fputs(line.str().c_str(), stdout);
        std::fflush(stdout);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        if (active) MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
