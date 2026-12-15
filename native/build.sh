#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${EIGEN_INCLUDE:?Set EIGEN_INCLUDE to the directory containing Eigen/Dense}"
: "${MKL_INCLUDE:?Set MKL_INCLUDE to the directory containing mkl.h}"
: "${MKL_LIB:?Set MKL_LIB to the directory containing libmkl_rt.so.2}"
mkdir -p bin
for mode in window fixed; do
  mkdir -p "objects_$mode"
  objects=()
  for file in "source_$mode"/*.cpp; do
    obj="objects_$mode/$(basename "${file%.cpp}").o"
    "${CXX:-g++}" -O3 -fopenmp -std=c++11 -I"$EIGEN_INCLUDE" -I"$MKL_INCLUDE" -c "$file" -o "$obj"
    objects+=("$obj")
  done
  "${CXX:-g++}" -fopenmp -o "bin/slemm_$mode" "${objects[@]}" -L"$MKL_LIB" -Wl,-rpath,"$MKL_LIB" -l:libmkl_rt.so.2 -lpthread -lm -ldl
done
# IFAM_FIRSTFIT is deliberately not defined: the paper uses post-window fusion.
