#!/bin/sh
# Build the MLIR reader against the selected LLVM installation and its libMLIR.
set -eu
config=${LLVM_CONFIG:-llvm-config-22}
libs=$("$config" --libdir)
# llvm-config prints a list of compiler and linker arguments.
# shellcheck disable=SC2046
exec "${CXX:-g++}" $("$config" --cxxflags) -O2 "$(dirname "$0")/reader.cpp" \
    -o "${1:-irbridge-read}" -L"$libs" -Wl,-rpath,"$libs" -lMLIR $("$config" --libs --link-shared)
