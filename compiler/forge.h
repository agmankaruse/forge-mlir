#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace forge {
struct Shape {
  int m, k, n;
  int64_t bytes() const { return int64_t(m) * n * 4; }
};
enum class Op { Matmul, Bias, Gelu, Fused };
constexpr int threads = 16;
struct Tile {
  int rows, cols; // number of outputs computed by each thread along each axis
};
struct Kernel {
  Op op;
  std::string name;
  int input,
      output; // -1 denotes the external input/output, otherwise a scratch slot
  int gridX, gridY;
  Tile tile;
};
struct Plan {
  Shape shape{};
  std::vector<Kernel> kernels;
  int slots = 0;
  std::string ir;
};
Plan lower(const std::string &file, bool fuse, Tile tile);
void emit(const Plan &plan, const std::string &directory,
          const std::string &arch, bool host);
} // namespace forge
