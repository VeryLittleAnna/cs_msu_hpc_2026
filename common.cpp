#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>

namespace {
int integer(const std::string& s) {
    std::size_t used = 0;
    const int value = std::stoi(s, &used);
    if (used != s.size())
        throw std::invalid_argument("Invalid integer: " + s);
    return value;
}
double real(const std::string& s) {
    std::size_t used = 0;
    const double value = std::stod(s, &used);
    if (used != s.size() || !std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Expected a finite positive number: " + s);
    return value;
}
void validate_params(const Params& p) {
    if (p.n < 4 || p.steps < 1 || p.threads < 1 || p.export_every < 1 || p.sample_stride < 1)
        throw std::invalid_argument("Require N >= 4 and positive steps, threads and strides");
    if (p.mode != "check" && p.mode != "bench" && p.mode != "export")
        throw std::invalid_argument("Mode must be check, bench or export");
    if (p.mode == "export" && p.output.empty())
        throw std::invalid_argument("Export mode requires --output");
}

void json_indices(std::ofstream& f, const std::vector<int>& v) {
    f << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) f << ',';
        f << v[i];
    }
    f << ']';
}
} // namespace

bool parse_args(int argc, char** argv, Params& p, bool parallel) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "Variant 7 wave equation; N = number of intervals.\n"
                      << "--n 32 --steps 20 --dt 0.001 --lx 1 --ly 1 --lz 1\n"
                      << "--mode check|bench|export [--threads P (OpenMP only)]\n"
                      << "Export: --output NEW_DIRECTORY --export-every 1 --sample-stride 1\n";
            return false;
        }
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--n") p.n = integer(value);
        else if (key == "--steps") p.steps = integer(value);
        else if (key == "--threads" && parallel) p.threads = integer(value);
        else if (key == "--dt") p.dt = real(value);
        else if (key == "--lx") p.lx = real(value);
        else if (key == "--ly") p.ly = real(value);
        else if (key == "--lz") p.lz = real(value);
        else if (key == "--mode") p.mode = value;
        else if (key == "--output") p.output = value;
        else if (key == "--export-every") p.export_every = integer(value);
        else if (key == "--sample-stride") p.sample_stride = integer(value);
        else throw std::invalid_argument("Unknown option: " + key);
    }
    validate_params(p);
    return true;
}

Grid make_grid(const Params& p) {
    Grid g = {0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    g.n = p.n;
    g.nz = p.n + 1;
    g.sy = g.nz;
    g.sx = (static_cast<std::size_t>(p.n) + 2) * g.sy;
    g.size = (static_cast<std::size_t>(p.n) + 2) * g.sx;
    g.active = static_cast<std::size_t>(p.n) * p.n * (p.n - 1);
    g.hx = p.lx / p.n; g.hy = p.ly / p.n; g.hz = p.lz / p.n;
    g.cx = (p.dt / g.hx) * (p.dt / g.hx);
    g.cy = (p.dt / g.hy) * (p.dt / g.hy);
    g.cz = (p.dt / g.hz) * (p.dt / g.hz);
    const double cfl2 = g.cx + g.cy + g.cz;
    if (!std::isfinite(cfl2) || cfl2 > 1.0 || cfl2 <= 0.0)
        throw std::invalid_argument("Unstable or invalid time step: dt^2 * sum(1/h^2) must be <= 1");
    const double pi = std::acos(-1.0);
    g.omega = pi * std::sqrt(4 / (p.lx * p.lx) + 4 / (p.ly * p.ly) + 1 / (p.lz * p.lz));
    return g;
}

Fields allocate_fields(const Grid& g) {
    Fields f;
    f.cur.resize(g.size); f.prev.resize(g.size); f.next.resize(g.size);
    f.sin_x.resize(g.n + 2); f.sin_y.resize(g.n + 2); f.sin_z.resize(g.nz);
    return f;
}

void fill_sine_tables(Fields& f, const Grid& g) {
    const double pi = std::acos(-1.0);
    for (int i = 1; i <= g.n; ++i) {
        f.sin_x[i] = std::sin(2 * pi * (i - 1) / g.n);
        f.sin_y[i] = f.sin_x[i];
    }
    for (int k = 1; k < g.n; ++k) f.sin_z[k] = std::sin(pi * k / g.n);
}

void fill_initial_field(Fields& f, const Grid& g) {
    for (int i = 1; i <= g.n; ++i)
        for (int j = 1; j <= g.n; ++j) {
            const double xy = f.sin_x[i] * f.sin_y[j];
            const std::size_t row = i * g.sx + j * g.sy;
            for (int k = 1; k < g.n; ++k) f.cur[row + k] = xy * f.sin_z[k];
        }
}

void fill_halo_row(std::vector<double>& u, const Grid& g, int i) {
    for (int k = 1; k < g.n; ++k) {
        u[i * g.sy + k] = u[g.n * g.sx + i * g.sy + k];
        u[(g.n + 1) * g.sx + i * g.sy + k] = u[g.sx + i * g.sy + k];
        u[i * g.sx + k] = u[i * g.sx + g.n * g.sy + k];
        u[i * g.sx +(g.n + 1) * g.sy + k] = u[i * g.sx + g.sy + k];
    }
}
void fill_halos(std::vector<double>& u, const Grid& g) {
    for (int i = 1; i <= g.n; ++i) fill_halo_row(u, g, i);
}

void init_output(Output& out, const Params& p, const Grid& g, bool relative_error) {
    if (p.mode != "export") return;
    if (mkdir(p.output.c_str(), 0777) != 0)
        throw std::runtime_error("Cannot create export directory");
    for (int i = 0; i < g.n; i += p.sample_stride) { out.xs.push_back(i); out.ys.push_back(i); }
    for (int k = 0; k < g.n; k += p.sample_stride) out.zs.push_back(k);
    out.zs.push_back(g.n);
    std::ofstream meta(p.output + "/metadata.json");
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    const std::uint16_t endian_test = 1;
    const bool little = *reinterpret_cast<const unsigned char*>(&endian_test) == 1;
    const char* byte_order = "big";
    if (little) byte_order = "little";
    meta << std::setprecision(17)
         << "{\n\"variant\":7,\"N_intervals\":" << p.n
         << ",\"L\":[" << p.lx << ',' << p.ly << ',' << p.lz << ']'
         << ",\"dt\":" << p.dt << ",\"steps\":" << p.steps
         << ",\"export_every\":" << p.export_every
         << ",\"dtype\":\"float64\",\"byte_order\":\"" << byte_order
         << "\",\"order\":\"x,y,z (z contiguous)\",\"periodic\":[true,true,false],\n\"x_indices\":";
    json_indices(meta, out.xs); meta << ",\n\"y_indices\":"; json_indices(meta, out.ys);
    meta << ",\n\"z_indices\":"; json_indices(meta, out.zs); meta << ",\n\"sample_stride\":" << p.sample_stride
         << ",\n\"point_fields\":{"
         << "\"solution\":{\"pattern\":\"field_{step}.bin\",\"first_step\":0},"
         << "\"error\":{\"pattern\":\"error_{step}.bin\",\"first_step\":0,\"definition\":\"u[n]-u_exact(t[n])\"},"
         << "\"change\":{\"pattern\":\"change_{step}.bin\",\"first_step\":1,\"definition\":\"u[n]-u[n-1]\"},"
         << "\"residual\":{\"pattern\":\"residual_{step}.bin\",\"first_step\":2,"
         << "\"definition\":\"(u[n]-2*u[n-1]+u[n-2])/dt^2-Laplacian_h(u[n-1])\","
         << "\"time_offset_steps\":-1,\"z_boundaries\":\"zero boundary-condition defect\"}";
    if (relative_error)
        meta << ",\"relative_error\":{\"pattern\":\"relative_error_{step}.bin\",\"first_step\":0,"
             << "\"definition\":\"abs(u[n]-u_exact(t[n]))/abs(u_exact(t[n]))\","
             << "\"denominator_epsilon\":1e-12,\"small_denominator_value\":0}";
    meta << "}\n}\n";
    meta.close();
    out.csv.open(p.output + "/diagnostics.csv");
    out.csv.exceptions(std::ios::failbit | std::ios::badbit);
    out.csv << "step,time,max_error,max_change,rms_change,max_residual,snapshot\n";
}

void write_layer(Output& out, const Params& p, const Grid& g, const std::vector<double>& u, const Fields& fields, const Diagnostics& d) {
    if (p.mode != "export") return;
    std::string name;
    if (d.step % p.export_every == 0 || d.step == p.steps) {
        name = "field_" + std::to_string(d.step) + ".bin";
        const char* prefixes[] = {"field_", "error_", "change_", "residual_"};
        const double time_factor = std::cos(g.omega * (d.step * p.dt));
        for (int kind = 0; kind < 4; ++kind) {
            if ((kind == 2 && d.step < 1) || (kind == 3 && d.step < 2)) continue;
            std::ofstream file(p.output + "/" + prefixes[kind] + std::to_string(d.step) + ".bin",
                               std::ios::binary);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            std::vector<double> row; row.reserve(out.zs.size());
            for (int i : out.xs) for (int j : out.ys) {
                row.clear();
                for (int k : out.zs) {
                    const std::size_t q = (i+1)*g.sx + (j+1)*g.sy + k;
                    double value = u[q];
                    if (kind == 1)
                        value -= fields.sin_x[i+1] * fields.sin_y[j+1] * time_factor * fields.sin_z[k];
                    if (kind == 2) value -= fields.cur[q];
                    if (kind == 3) {
                        value = 0.0;
                        if (k > 0 && k < g.n) {
                            const double center = fields.cur[q];
                            const double lap = g.cx*(fields.cur[q-g.sx] - 2*center + fields.cur[q+g.sx])
                                             + g.cy*(fields.cur[q-g.sy] - 2*center + fields.cur[q+g.sy])
                                             + g.cz*(fields.cur[q-1] - 2*center + fields.cur[q+1]);
                            value = (u[q] - 2*center + fields.prev[q] - lap) / (p.dt*p.dt);
                        }
                    }
                    row.push_back(value);
                }
                file.write(reinterpret_cast<const char*>(row.data()),
                           static_cast<std::streamsize>(row.size()*sizeof(double)));
            }
        }
    }
    write_diagnostics(out, p, d, name);
}

void write_diagnostics(Output& out, const Params& p, const Diagnostics& d, const std::string& snapshot) {
    out.csv << std::setprecision(17) << d.step << ',' << d.step*p.dt << ',' << d.error << ',';
    if (d.step > 0) out.csv << d.change;
    out.csv << ',';
    if (d.step > 0) out.csv << d.rms_change;
    out.csv << ',';
    if (d.step > 1) out.csv << d.residual;
    out.csv << ',' << snapshot << '\n';
}

timespec timer_now() {
    timespec value;
    if (::clock_gettime(CLOCK_MONOTONIC, &value) != 0)
        throw std::system_error(errno, std::generic_category(), "clock_gettime(CLOCK_MONOTONIC)");
    return value;
}

timespec timer_resolution() {
    timespec value;
    if (::clock_getres(CLOCK_MONOTONIC, &value) != 0)
        throw std::system_error(errno, std::generic_category(), "clock_getres(CLOCK_MONOTONIC)");
    return value;
}

double elapsed_seconds(const timespec& start, const timespec& end) {
    // Subtract integer components first: absolute timestamps can be large.
    time_t seconds = end.tv_sec - start.tv_sec;
    long nanoseconds = end.tv_nsec - start.tv_nsec;
    if (nanoseconds < 0) {
        --seconds;
        nanoseconds += 1000000000L;
    }
    return static_cast<double>(seconds) + static_cast<double>(nanoseconds) * 1e-9;
}

double seconds_since(const timespec& start) {
    return elapsed_seconds(start, timer_now());
}

void print_result(const Params& p, const Grid& g, const char* implementation,
                  int actual_threads, const Timings& timing,
                  const std::vector<Diagnostics>& history, int mpi_ranks) {
    double max_error = 0;
    for (const auto& d : history) max_error = std::max(max_error, d.error);
    const timespec resolution = timer_resolution();
    const char* benchmark_time = "total_seconds";
    if (mpi_ranks != 0) benchmark_time = "max_rank_total_seconds";
    std::cout << std::setprecision(17)
              << "implementation=" << implementation << " mode=" << p.mode
              << " N_intervals=" << p.n << " threads=" << actual_threads
              << " steps=" << p.steps << " dt=" << p.dt << " final_time=" << p.steps*p.dt
              << " Lx=" << p.lx << " Ly=" << p.ly << " Lz=" << p.lz
              << " updated_nodes=" << g.active << " field_bytes=" << 3*g.size*sizeof(double)
              << " cfl_squared=" << g.cx+g.cy+g.cz
              << " benchmark_time=" << benchmark_time;
    if (mpi_ranks)
        std::cout << " ranks=" << mpi_ranks << " total_seconds_scope=rank0";
    std::cout << " clock=CLOCK_MONOTONIC clock_resolution_sec=" << resolution.tv_sec
              << " clock_resolution_nsec=" << resolution.tv_nsec << '\n';
    std::cout << std::fixed << std::setprecision(9)
              << "init_seconds=" << timing.init_seconds
              << " solve_seconds=" << timing.solve_seconds
              << " steps_seconds=" << timing.steps_seconds
              << " total_seconds=" << timing.total_seconds;
    if (p.mode == "export")
        std::cout << " export_wall_seconds=" << timing.steps_seconds << " timing_valid_for_benchmark=false";
    std::cout.unsetf(std::ios_base::floatfield);
    if (p.mode == "bench")
        std::cout << " error_computed=false\n";
    else
        std::cout << std::setprecision(17)
                  << " max_error_all_steps=" << max_error << " final_error=" << history.back().error << '\n';
    if (p.mode == "check") {
        std::cout << "step,time,max_error,max_change,rms_change,max_residual\n";
        for (const auto& d : history) {
            std::cout << d.step << ',' << d.step*p.dt << ',' << d.error << ',';
            if (d.step > 0) std::cout << d.change;
            std::cout << ',';
            if (d.step > 0) std::cout << d.rms_change;
            std::cout << ',';
            if (d.step > 1) std::cout << d.residual;
            std::cout << '\n';
        }
    }
}
