#pragma once

#include <time.h>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

// N is the number of intervals, not the number of stored grid points.
struct Params {
    int n = 32, steps = 20, threads = 1;
    double lx = 1.0, ly = 1.0, lz = 1.0, dt = 0.001;
    std::string mode = "check", output;
    int export_every = 1, sample_stride = 1;
};

struct Grid {
    int n, nz;
    std::size_t sy, sx, size, active;
    double hx, hy, hz, cx, cy, cz, omega;
};

struct Diagnostics {
    int step;
    double error, change, rms_change, residual;
    Diagnostics(int s = 0, double e = 0, double d = 0, double rms = 0, double r = 0)
        : step(s), error(e), change(d), rms_change(rms), residual(r) {}
};
struct Fields {
    std::vector<double> prev, cur, next;
    std::vector<double> sin_x, sin_y, sin_z;
};
struct Timings {
    double init_seconds, solve_seconds, steps_seconds, total_seconds;
};
struct Output {
    std::ofstream csv;
    std::vector<int> xs, ys, zs;
};

bool parse_args(int argc, char** argv, Params& p, bool parallel);
Grid make_grid(const Params& p);
Fields allocate_fields(const Grid& g);
void fill_sine_tables(Fields& f, const Grid& g);
void fill_initial_field(Fields& f, const Grid& g);
void fill_halo_row(std::vector<double>& u, const Grid& g, int i);
void fill_halos(std::vector<double>& u, const Grid& g);
void init_output(Output& out, const Params& p, const Grid& g, bool relative_error = false);
void write_diagnostics(Output& out, const Params& p, const Diagnostics& d, const std::string& snapshot);
void write_layer(Output& out, const Params& p, const Grid& g,
                 const std::vector<double>& u, const Fields& fields, const Diagnostics& d);
void print_result(const Params& p, const Grid& g, const char* implementation,
                  int actual_threads, const Timings& timing,
                  const std::vector<Diagnostics>& history, int mpi_ranks = 0);
timespec timer_now();
timespec timer_resolution();
double elapsed_seconds(const timespec& start, const timespec& end);
double seconds_since(const timespec& start);
