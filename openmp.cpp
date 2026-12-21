#include "common.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <omp.h>

static void fill_initial_field_parallel(Fields& fields, const Grid& grid, int threads) {
    // resize zero-initializes buffers; the z boundary nodes remain exactly zero.
    #pragma omp parallel for num_threads(threads) collapse(2) schedule(static)
    for (int i = 1; i <= grid.n; ++i) {
        for (int j = 1; j <= grid.n; ++j) {
            const double xy = fields.sin_x[i] * fields.sin_y[j];
            const std::size_t row = i * grid.sx + j * grid.sy;
            for (int k = 1; k < grid.n; ++k)
                fields.cur[row + k] = xy * fields.sin_z[k];
        }
    }
}

static int run(const Params& p, const Grid& grid, std::vector<Diagnostics>& history,
               Timings& timing) {
    Fields fields = allocate_fields(grid);
    const bool exporting = p.mode == "export";
    const bool detailed = p.mode != "bench";
    const double inv_dt2 = 1.0 / (p.dt * p.dt);
    const std::size_t sx = grid.sx, sy = grid.sy;
    const double cx = grid.cx, cy = grid.cy, cz = grid.cz;
    Output out;
    init_output(out, p, grid);
    int actual_threads = 1;
    double error = 0, change = 0, sumdiff = 0, residual = 0;
    std::exception_ptr failure;
    const auto solve_start = timer_now();
    fill_sine_tables(fields, grid);
    fill_initial_field_parallel(fields, grid, p.threads);
    timing.init_seconds = seconds_since(solve_start);
    if (exporting)
        write_layer(out, p, grid, fields.cur, fields, history[0]);
    const auto steps_start = timer_now();
    #pragma omp parallel num_threads(p.threads) shared(fields, actual_threads, failure, error, change, sumdiff, residual)
    {
        #pragma omp single nowait
        actual_threads = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int i = 1; i <= grid.n; ++i) fill_halo_row(fields.cur, grid, i);

        for (int step = 1; step <= p.steps; ++step) {
            const double time_factor = detailed ? std::cos(grid.omega * (step*p.dt)) : 0.0;
            const double base = step == 1 ? 1.0 : 2.0;
            const double previous_factor = step == 1 ? 0.0 : 1.0;
            const double lap_factor = step == 1 ? 0.5 : 1.0;
            if (detailed) {
                #pragma omp single
                { error = change = sumdiff = residual = 0; }
            }
            #pragma omp for collapse(2) schedule(static)
            for (int i = 1; i <= grid.n; ++i) {
                for (int j = 1; j <= grid.n; ++j) {
                    const std::size_t row = i*sx + j*sy;
                    for (int k = 1; k < grid.n; ++k) {
                        const std::size_t q = row + k;
                        const double center = fields.cur[q];
                        const double lap = cx*(fields.cur[q-sx] - 2*center + fields.cur[q+sx])
                                         + cy*(fields.cur[q-sy] - 2*center + fields.cur[q+sy])
                                         + cz*(fields.cur[q-1] - 2*center + fields.cur[q+1]);
                        const double value = base*center - previous_factor*fields.prev[q] + lap_factor*lap;
                        fields.next[q] = value;
                    }
                }
            }
            if (detailed) {
                #pragma omp for collapse(2) schedule(static) reduction(max:error,change,residual) reduction(+:sumdiff)
                for (int i = 1; i <= grid.n; ++i) {
                    for (int j = 1; j <= grid.n; ++j) {
                        const std::size_t row = i*sx + j*sy;
                        const double exact_xy = fields.sin_x[i] * fields.sin_y[j] * time_factor;
                        for (int k = 1; k < grid.n; ++k) {
                            const std::size_t q = row + k;
                            const double center = fields.cur[q];
                            error = std::max(error, std::abs(fields.next[q] - exact_xy*fields.sin_z[k]));
                            const double diff = fields.next[q] - center;
                            change = std::max(change, std::abs(diff));
                            sumdiff += diff*diff;
                            // Equation residual belongs to layer step-1.
                            if (step > 1) {
                                const double lap = cx*(fields.cur[q-sx] - 2*center + fields.cur[q+sx])
                                                 + cy*(fields.cur[q-sy] - 2*center + fields.cur[q+sy])
                                                 + cz*(fields.cur[q-1] - 2*center + fields.cur[q+1]);
                                residual = std::max(residual,
                                    std::abs((fields.next[q] - 2*center + fields.prev[q] - lap)*inv_dt2));
                            }
                        }
                    }
                }
            }
            #pragma omp for schedule(static)
            for (int i = 1; i <= grid.n; ++i) fill_halo_row(fields.next, grid, i);
            #pragma omp single
            {
                // Exceptions must not escape an OpenMP structured block.
                try {
                    if (detailed) {
                        history[step] = {step, error, change, std::sqrt(sumdiff/grid.active), residual};
                        if (exporting)
                            write_layer(out, p, grid, fields.next, fields, history[step]);
                    }
                    fields.prev.swap(fields.cur);
                    fields.cur.swap(fields.next);
                } catch (...) { failure = std::current_exception(); }
            }
            // The single's implicit barrier makes this decision uniform for the team.
            if (failure) break;
        }
    }
    const auto end = timer_now();
    if (failure) std::rethrow_exception(failure);
    timing.solve_seconds = elapsed_seconds(solve_start, end);
    timing.steps_seconds = elapsed_seconds(steps_start, end);
    return actual_threads;
}

int main(int argc, char** argv) {
    try {
        const auto total_start = timer_now();
        Params p;
        if (!parse_args(argc, argv, p, true)) return 0;
        const Grid grid = make_grid(p);
        omp_set_dynamic(0);
        std::vector<Diagnostics> history;
        if (p.mode != "bench") history.resize(static_cast<std::size_t>(p.steps) + 1);
        Timings timing;
        const int actual_threads = run(p, grid, history, timing);
        timing.total_seconds = seconds_since(total_start);
        print_result(p, grid, "openmp", actual_threads, timing, history);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
