#include "mpi_domain.h"
#include "common.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>

int mpi_part_size(int length, int parts, int coordinate) {
    return length / parts + (coordinate < length % parts);
}

int mpi_part_begin(int length, int parts, int coordinate) {
    return coordinate * (length / parts) + std::min(coordinate, length % parts);
}

MpiBlock make_mpi_block(int n) {
    MpiBlock b = {};
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Dims_create(ranks, 3, b.dims);
    int lengths[] = {n, n, n-1}, periods[] = {1, 1, 0};
    for (int axis = 0; axis < 3; ++axis)
        if (b.dims[axis] > lengths[axis])
            throw std::invalid_argument("MPI grid has more blocks than nodes along an axis");
    MPI_Cart_create(MPI_COMM_WORLD, 3, b.dims, periods, 0, &b.comm);
    int rank, coordinates[3];
    MPI_Comm_rank(b.comm, &rank);
    MPI_Cart_coords(b.comm, rank, 3, coordinates);
    b.size = 1;
    for (int axis = 2; axis >= 0; --axis) {
        b.count[axis] = mpi_part_size(lengths[axis], b.dims[axis], coordinates[axis]);
        b.origin[axis] = mpi_part_begin(lengths[axis], b.dims[axis], coordinates[axis]) + (axis == 2);
        b.stride[axis] = b.size;
        const std::size_t extent = static_cast<std::size_t>(b.count[axis]) + 2;
        if (b.size > std::numeric_limits<std::size_t>::max() / extent)
            throw std::overflow_error("MPI block size overflow");
        b.size *= extent;
        MPI_Cart_shift(b.comm, axis, 1, &b.neighbors[axis][0], &b.neighbors[axis][1]);
    }
    return b;
}

MpiHalo allocate_halo(const MpiBlock& b) {
    std::size_t capacity = 0;
    for (int axis = 0; axis < 3; ++axis) {
        if (b.dims[axis] == 1) continue;
        const std::size_t count = static_cast<std::size_t>(b.count[(axis+1)%3]) * b.count[(axis+2)%3];
        capacity = std::max(capacity, count);
    }
    if (capacity > INT_MAX) throw std::overflow_error("MPI face exceeds MPI count limit");
    MpiHalo halo;
    halo.send.resize(capacity);
    halo.receive.resize(capacity);
    return halo;
}

void exchange_halo(std::vector<double>& u, const MpiBlock& b, MpiHalo& halo, MpiPhaseTimes& times) {
    for (int axis = 0; axis < 3; ++axis) {
        const int a = (axis+1)%3, c = (axis+2)%3;
        const std::size_t pitch = b.stride[axis];
        for (int direction = 0; direction < 2; ++direction) {
            std::size_t src = b.count[axis] * pitch;
            std::size_t dst = 0;
            if (direction == 0) {
                src = pitch;
                dst = (static_cast<std::size_t>(b.count[axis])+1) * pitch;
            }
            const int to = b.neighbors[axis][direction], from = b.neighbors[axis][1-direction];
            if (b.dims[axis] == 1) {
                const auto start = timer_now();
                for (int i = 1; i <= b.count[a]; ++i)
                    for (int j = 1; j <= b.count[c]; ++j) {
                        const std::size_t q = i*b.stride[a] + j*b.stride[c];
                        if (axis == 2) {
                            u[dst+q] = 0.0;
                        } else {
                            u[dst+q] = u[src+q];
                        }
                    }
                times.unpack += seconds_since(start);
                continue;
            }

            std::size_t pos = 0;
            auto start = timer_now();
            if (to != MPI_PROC_NULL)
                for (int i = 1; i <= b.count[a]; ++i)
                    for (int j = 1; j <= b.count[c]; ++j)
                        halo.send[pos++] = u[src + i*b.stride[a] + j*b.stride[c]];
            times.pack += seconds_since(start);

            const int entries = b.count[a] * b.count[c];
            const int tag = 2*axis + direction;
            start = timer_now();
            MPI_Sendrecv(halo.send.data(), entries, MPI_DOUBLE, to, tag,
                         halo.receive.data(), entries, MPI_DOUBLE, from, tag, b.comm, MPI_STATUS_IGNORE);
            times.exchange += seconds_since(start);

            start = timer_now();
            pos = 0;
            for (int i = 1; i <= b.count[a]; ++i)
                for (int j = 1; j <= b.count[c]; ++j) {
                    const std::size_t q = i*b.stride[a] + j*b.stride[c];
                    if (from == MPI_PROC_NULL) {
                        u[dst+q] = 0.0;
                    } else {
                        u[dst+q] = halo.receive[pos++];
                    }
                }
            times.unpack += seconds_since(start);
        }
    }
}
