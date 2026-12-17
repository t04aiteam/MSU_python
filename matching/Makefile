# No Boost; Eigen headers from EIGEN_INC (default /usr/include/eigen3: apt install libeigen3-dev)
CXX ?= g++
EIGEN_INC ?= /usr/include/eigen3
STD ?= -std=gnu++17
FSLIB ?=
CXXFLAGS = -O3 -fopenmp $(STD) -I$(EIGEN_INC)

all: match

match: main.cpp matcher.cpp matcher.h include.h
	$(CXX) $(CXXFLAGS) main.cpp matcher.cpp -o match $(FSLIB)

clean:
	rm -f match
