#include "forge.h"

#include <algorithm>
#include <climits>
#include <llvm/Config/llvm-config.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Dialect.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <stdexcept>

static_assert(LLVM_VERSION_MAJOR == 19,
              "Use the matching LLVM/MLIR 19 development packages");

namespace forge {
namespace {
using namespace mlir;

// Keep the graph language small. Generic syntax is parsed by MLIR. The verifier
// below checks the whole chain including operand identity and use counts.
class ForgeDialect final : public Dialect {
public:
  explicit ForgeDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<ForgeDialect>()) {
    allowUnknownOperations();
  }
  static StringRef getDialectNamespace() { return "forge"; }
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

RankedTensorType tensor(Type type, int rank) {
  auto t = dyn_cast<RankedTensorType>(type);
  require(t && t.hasStaticShape() && t.getRank() == rank &&
              t.getElementType().isF32() && !t.getEncoding(),
          "expected a static, dense, ranked f32 tensor");
  int64_t elements = 1;
  for (auto d : t.getShape()) {
    require(d > 0 && d <= INT_MAX - 128 && elements <= INT_MAX / d,
            "invalid or oversized tensor");
    elements *= d;
  }
  return t;
}

Shape check(func::FuncOp f) {
  require(f.getBody().hasOneBlock() && f.getNumArguments() == 3 &&
              f.getNumResults() == 1,
          "expected one block with arguments (x, weight, bias) and one result");
  auto x = f.getArgument(0), w = f.getArgument(1), bias = f.getArgument(2);
  auto a = tensor(x.getType(), 2), b = tensor(w.getType(), 2),
       c = tensor(bias.getType(), 1);
  auto y = tensor(f.getResultTypes()[0], 2);
  require(a.getDimSize(1) == b.getDimSize(0) &&
              a.getDimSize(0) == y.getDimSize(0) &&
              b.getDimSize(1) == y.getDimSize(1) &&
              c.getDimSize(0) == b.getDimSize(1),
          "expected [M,K] x [K,N] with [N] bias and [M,N] result");
  Block &block = f.front();
  Value prev;
  for (Operation &op : block.without_terminator()) {
    auto name = op.getName().getStringRef();
    require(op.getNumRegions() == 0 && op.getNumResults() == 1 &&
                op.getResult(0).getType() == y && op.getAttrs().empty() &&
                op.getResult(0).hasOneUse(),
            "expected a single-use [M,N] result and no operation attributes or "
            "regions");
    if (!prev) {
      require(name == "forge.matmul" && op.getNumOperands() == 2 &&
                  op.getOperand(0) == x && op.getOperand(1) == w,
              "the graph must start with forge.matmul(x, weight)");
    } else if (name == "forge.bias_add") {
      require(op.getNumOperands() == 2 && op.getOperand(0) == prev &&
                  op.getOperand(1) == bias,
              "bias_add expects the previous result and bias");
    } else if (name == "forge.gelu") {
      require(op.getNumOperands() == 1 && op.getOperand(0) == prev,
              "gelu expects the previous result");
    } else
      throw std::runtime_error("unsupported operation: " + name.str());
    prev = op.getResult(0);
  }
  auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
  require(prev && ret && ret.getNumOperands() == 1 && ret.getOperand(0) == prev,
          "return the final tensor");
  return {int(a.getDimSize(0)), int(a.getDimSize(1)), int(b.getDimSize(1))};
}

// Match actual SSA producers. Replacing a multi-use intermediate would be
// unsound because its other consumers still need the original value.
void fuseEpilogue(func::FuncOp f) {
  IRRewriter rw(f.getContext());
  for (Operation &gelu : f.front().without_terminator()) {
    if (gelu.getName().getStringRef() != "forge.gelu")
      continue;
    auto *add = gelu.getOperand(0).getDefiningOp();
    if (!add || add->getName().getStringRef() != "forge.bias_add" ||
        !add->hasOneUse())
      continue;
    auto *mm = add->getOperand(0).getDefiningOp();
    if (!mm || mm->getName().getStringRef() != "forge.matmul" ||
        !mm->hasOneUse())
      continue;
    rw.setInsertionPoint(&gelu);
    OperationState state(gelu.getLoc(), "forge.matmul_bias_gelu");
    state.addOperands(
        {mm->getOperand(0), mm->getOperand(1), add->getOperand(1)});
    state.addTypes(gelu.getResultTypes());
    auto *fused = rw.create(state);
    rw.replaceOp(&gelu, fused->getResults());
    rw.eraseOp(add);
    rw.eraseOp(mm);
    return;
  }
}

int divUp(int x, int y) { return 1 + (x - 1) / y; }

void schedule(Plan &p, func::FuncOp f, Tile tile) {
  // Each op consumes only the previous tensor. Assign the first free slot,
  // keeping the input live through the end of its consumer kernel.
  int src = -1;
  for (Operation &op : f.front().without_terminator()) {
    StringRef name = op.getName().getStringRef();
    Op kind;
    if (name == "forge.matmul")
      kind = Op::Matmul;
    else if (name == "forge.gelu")
      kind = Op::Gelu;
    else if (name == "forge.bias_add")
      kind = Op::Bias;
    else if (name == "forge.matmul_bias_gelu")
      kind = Op::Fused;
    else
      throw std::runtime_error("unexpected lowered operation");
    bool last = isa<func::ReturnOp>(op.getNextNode());
    int dst = last ? -1 : (src == 0 ? 1 : 0);
    p.slots = std::max(p.slots, dst + 1);
    auto t = (kind == Op::Matmul || kind == Op::Fused) ? tile : Tile{1, 1};
    auto symbol =
        "k" + std::to_string(p.kernels.size()) + "_" + name.drop_front(6).str();
    int gx = divUp(p.shape.n, threads * t.cols),
        gy = divUp(p.shape.m, threads * t.rows);
    require(gy <= 65535, "grid exceeds the CUDA y dimension");
    p.kernels.push_back({kind, symbol, src, dst, gx, gy, t});
    src = dst;
  }
}
} // namespace

Plan lower(const std::string &file, bool fuse, Tile tile) {
  MLIRContext ctx;
  ctx.getOrLoadDialect<ForgeDialect>();
  ctx.getOrLoadDialect<func::FuncDialect>();
  auto module = parseSourceFile<ModuleOp>(file, &ctx);
  require(module && succeeded(verify(*module)),
          "failed to parse or verify input MLIR");
  auto &ops = module->getBody()->getOperations();
  require(ops.size() == 1 && isa<func::FuncOp>(ops.front()),
          "expected one func.func in the module");
  auto f = cast<func::FuncOp>(ops.front());
  Plan p;
  p.shape = check(f);
  if (fuse)
    fuseEpilogue(f);
  require(succeeded(verify(*module)), "invalid MLIR after fusion");
  schedule(p, f, tile);
  llvm::raw_string_ostream out(p.ir);
  module->print(out);
  return p;
}
} // namespace forge
