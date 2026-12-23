cmake_minimum_required(VERSION 3.20)
project(forge_mlir LANGUAGES CXX)

# Debian and Ubuntu ship LLVM and MLIR as monolithic shared libraries.
# Picking both from the same prefix avoids mixing incompatible C++ ABIs.
find_program(LLVM_CONFIG NAMES llvm-config-19 llvm-config REQUIRED)
execute_process(COMMAND "${LLVM_CONFIG}" --prefix OUTPUT_VARIABLE default_prefix
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(LLVM_ROOT "${default_prefix}" CACHE PATH "LLVM 19 installation with MLIR and NVPTX")
find_path(LLVM_INCLUDE llvm/IR/IRBuilder.h PATHS "${LLVM_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_path(MLIR_INCLUDE mlir/IR/BuiltinOps.h PATHS "${LLVM_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(MLIR_LIB NAMES MLIR PATHS "${LLVM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(LLVM_LIB NAMES LLVM LLVM-19 PATHS "${LLVM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
add_executable(forgec compiler/main.cpp compiler/graph.cpp compiler/codegen.cpp)
target_compile_features(forgec PRIVATE cxx_std_17)
target_compile_options(forgec PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(forgec SYSTEM PRIVATE "${LLVM_INCLUDE}" "${MLIR_INCLUDE}")
target_link_libraries(forgec PRIVATE "${MLIR_LIB}" "${LLVM_LIB}")

enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME compiler COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_compiler.py"
         --compiler $<TARGET_FILE:forgec>)
add_test(NAME tools COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_tools.py")
