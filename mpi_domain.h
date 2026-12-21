#pragma once

#include <mpi.h>
#include <cstddef>
#include <vector>

struct MpiBlock {
    MPI_Comm comm;
    int dims[3], origin[3], count[3], neighbors[3][2];
    std::size_t stride[3], size;
};

struct MpiPhaseTimes {
    double pack = 0, exchange = 0, unpack = 0, update = 0;
};

struct MpiHalo {
    std::vector<double> send, receive;
};

int mpi_part_size(int length, int parts, int coordinate);
int mpi_part_begin(int length, int parts, int coordinate);
MpiBlock make_mpi_block(int n);
MpiHalo allocate_halo(const MpiBlock& block);
void exchange_halo(std::vector<double>& u, const MpiBlock& block, MpiHalo& halo,
                   MpiPhaseTimes& times);
