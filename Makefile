CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O2 -std=c++11 -Wall -Wextra -Wpedantic
OPENMP_FLAGS = -fopenmp
CLOCK_LIBS = $(if $(filter Linux,$(shell uname -s)),-lrt,)

.PHONY: all clean clean-cuda
all: wave_serial wave_openmp

common.o: common.cpp common.h Makefile
	$(CXX) $(CXXFLAGS) -c common.cpp -o $@

wave_serial: serial.cpp common.h common.o
	$(CXX) $(CXXFLAGS) serial.cpp common.o -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(LDLIBS)

wave_openmp: openmp.cpp common.h common.o
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) openmp.cpp common.o -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(LDLIBS)

wave_mpi: mpi.cpp mpi_domain.cpp mpi_domain.h common.cpp common.h Makefile
	$(MPICXX) $(CXXFLAGS) mpi.cpp mpi_domain.cpp common.cpp -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(LDLIBS)

wave_mpi_openmp: mpi_openmp.cpp mpi_domain.cpp mpi_domain.h common.cpp common.h Makefile
	$(MPICXX) $(CXXFLAGS) $(OPENMP_FLAGS) mpi_openmp.cpp mpi_domain.cpp common.cpp -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(LDLIBS)


clean:
	rm -f common.o wave_serial wave_openmp wave_mpi wave_mpi_openmp

NVCC = nvcc
ARCH = sm_60
HOST_COMP = mpicc
CUDAFLAGS = -O2 -std=c++11
CUDA_LIBS = -lstdc++ -lm
CUDA_COMMON = -arch=$(ARCH) -ccbin=$(HOST_COMP) -DWAVE_CUDA_ARCH=\"$(ARCH)\" -DOMPI_SKIP_MPICXX=1

wave_mpi_cuda: mpi_cuda.cu cuda_update_region.h mpi_domain.cpp mpi_domain.h common.cpp common.h Makefile
	$(NVCC) $(CUDAFLAGS) $(CUDA_COMMON) mpi_cuda.cu mpi_domain.cpp common.cpp -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(CUDA_LIBS) $(LDLIBS)


clean-cuda:
	rm -f wave_mpi_cuda

