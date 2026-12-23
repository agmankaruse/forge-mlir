#include "forge.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <llvm/Support/FormatVariadic.h>
#include <llvm/Support/JSON.h>
#include <set>
#include <stdexcept>

namespace {
const char *usage = "forgec INPUT.mlir --out DIR [--no-fuse] [--tile "
                    "1x1|2x2|4x2|4x4] [--arch sm_80] [--host]";
void write(const std::string &file, const std::string &contents) {
  std::ofstream stream;
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream.open(file);
  stream << contents << '\n';
  stream.close();
}
std::string manifest(const forge::Plan &p, const std::string &arch) {
  using namespace llvm::json;
  Array kernels;
  for (auto &k : p.kernels) {
    bool matmul = k.op == forge::Op::Fused || k.op == forge::Op::Matmul;
    int shared = matmul ? 4 * forge::threads * forge::threads *
                              (k.tile.rows + k.tile.cols)
                        : 0;
    kernels.emplace_back(
        Object{{"name", k.name},
               {"grid", Array{k.gridX, k.gridY, 1}},
               {"block", Array{forge::threads, forge::threads, 1}},
               {"input", k.input},
               {"output", k.output},
               {"shared_bytes", shared},
               {"thread_tile", Array{k.tile.rows, k.tile.cols}}});
  }
  int64_t intermediates = p.kernels.size() - 1;
  Object data{
      {"shape", Array{p.shape.m, p.shape.k, p.shape.n}},
      {"arch", arch},
      {"dtype", "float32"},
      {"launches", int64_t(p.kernels.size())},
      {"intermediate_tensors", intermediates},
      {"workspace_bytes", p.slots * p.shape.bytes()},
      {"slots", p.slots},
      {"logical_intermediate_io_bytes", 2 * intermediates * p.shape.bytes()},
      {"kernels", std::move(kernels)}};
  return llvm::formatv("{0:2}", Value(std::move(data))).str();
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout << usage << "\n";
    return 0;
  }
  try {
    std::string dir, arch = "sm_80", tile = "2x2";
    bool host = false, fuse = true;
    if (argc < 2)
      throw std::runtime_error(usage);
    for (int i = 2; i < argc; ++i) {
      std::string option = argv[i];
      if (option == "--host")
        host = true;
      else if (option == "--no-fuse")
        fuse = false;
      else if (option == "--out" && i + 1 < argc)
        dir = argv[++i];
      else if (option == "--tile" && i + 1 < argc)
        tile = argv[++i];
      else if (option == "--arch" && i + 1 < argc)
        arch = argv[++i];
      else
        throw std::runtime_error(usage);
    }
    if (dir.empty() ||
        !std::set<std::string>{"1x1", "2x2", "4x2", "4x4"}.count(tile))
      throw std::runtime_error(usage);
    if (!std::set<std::string>{"sm_75", "sm_80", "sm_86", "sm_89", "sm_90"}
             .count(arch))
      throw std::runtime_error("unsupported architecture (sm_75/80/86/89/90)");
    auto p = forge::lower(argv[1], fuse, {tile[0] - '0', tile[2] - '0'});
    std::filesystem::create_directories(dir);
    write(dir + "/graph.mlir", p.ir);
    forge::emit(p, dir, arch, false);
    if (host)
      forge::emit(p, dir, arch, true);
    write(dir + "/plan.json", manifest(p, arch));
    std::cout << p.kernels.size() << " launch(es), "
              << p.slots * p.shape.bytes() << " scratch bytes in " << dir
              << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "forgec: " << e.what() << '\n';
    return 1;
  }
}
