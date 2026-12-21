# No CMake dependency. On this Mac: make CXX=/opt/homebrew/bin/g++-14
CXX = g++
CXXFLAGS = -O2 -std=c++11 -Wall -Wextra -Wpedantic
# Older Linux glibc provides clock_gettime in librt. No librt on macOS.
CLOCK_LIBS = $(if $(filter Linux,$(shell uname -s)),-lrt,)

.PHONY: all clean
all: wave_serial

common.o: common.cpp common.h Makefile
	$(CXX) $(CXXFLAGS) -c common.cpp -o $@

wave_serial: serial.cpp common.h common.o
	$(CXX) $(CXXFLAGS) serial.cpp common.o -o $@ $(LDFLAGS) $(CLOCK_LIBS) $(LDLIBS)

clean:
	rm -f common.o wave_serial
