#include "forge.h"

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/Host.h>
#include <stdexcept>

namespace forge {
namespace {
using namespace llvm;

// GPU and host validation use the same index arithmetic, masks, reduction,
// shared-memory layout and stores. Only the CUDA builtins and ABI differ.
class Lowering {
  Module &mod;
  LLVMContext &ctx;
  IRBuilder<> b;
  const Shape s;
  const Kernel &k;
  bool host;
  Function *fn;
  Value *x, *weight, *bias, *out;
  Value *tx, *ty, *baseRow, *baseCol;
  Type *fp;

  Value *num(int v) { return b.getInt32(v); }
  Value *offset(Value *a, int n) { return b.CreateAdd(a, num(n)); }
  Value *scale(Value *a, int n) { return b.CreateMul(a, num(n)); }
  Value *index(Value *row, int stride, Value *col) {
    return b.CreateAdd(scale(row, stride), col);
  }
  Value *inside(Value *i, int extent) {
    return b.CreateICmpULT(i, num(extent));
  }
  Value *load(Value *p, Value *idx) {
    return b.CreateLoad(fp, b.CreateGEP(fp, p, idx));
  }
  void store(Value *p, Value *idx, Value *value) {
    b.CreateStore(value, b.CreateGEP(fp, p, idx));
  }
  Value *zero() { return ConstantFP::get(fp, 0.0); }
  Value *masked(Value *p, Value *row, int rows, Value *col, int cols) {
    auto valid = b.CreateAnd(inside(row, rows), inside(col, cols));
    // Select a valid index before the load, including on a short K tail.
    auto address = b.CreateSelect(valid, index(row, cols, col), num(0));
    return b.CreateSelect(valid, load(p, address), zero());
  }
  Value *coord(Intrinsic::ID builtin, int axis) {
    if (!host)
      return b.CreateCall(Intrinsic::getDeclaration(&mod, builtin));
    return b.CreateCall(
        mod.getOrInsertFunction("forge_coord", b.getInt32Ty(), b.getInt32Ty()),
        {num(axis)});
  }
  void barrier() {
    if (host)
      b.CreateCall(mod.getOrInsertFunction("forge_barrier", b.getVoidTy()));
    else
      b.CreateCall(Intrinsic::getDeclaration(&mod, Intrinsic::nvvm_barrier0));
  }
  Value *shared(StringRef name, int count) {
    auto type = ArrayType::get(fp, count);
    Constant *init =
        host ? static_cast<Constant *>(ConstantAggregateZero::get(type))
             : static_cast<Constant *>(UndefValue::get(type));
    auto array = new GlobalVariable(
        mod, type, false, GlobalValue::InternalLinkage, init, name, nullptr,
        GlobalVariable::NotThreadLocal, host ? 0 : 3);
    array->setAlignment(Align(16));
    return array;
  }
  Value *gelu(Value *v) {
    // Match PyTorch gelu(approximate="tanh"). tanh.approx requires sm_75+.
    auto c = [&](float val) { return ConstantFP::get(fp, val); };
    auto cube = b.CreateFMul(b.CreateFMul(v, v), v);
    auto z = b.CreateFMul(c(0.7978845608028654f),
                          b.CreateFAdd(v, b.CreateFMul(c(0.044715f), cube)));
    Value *t;
    if (host)
      t = b.CreateCall(mod.getOrInsertFunction("tanhf", fp, fp), {z});
    else {
      auto type = FunctionType::get(fp, {fp}, false);
      auto op = InlineAsm::get(type, "tanh.approx.f32 $0, $1;", "=f,f", false);
      t = b.CreateCall(type, op, {z});
    }
    return b.CreateFMul(b.CreateFMul(c(0.5f), v), b.CreateFAdd(c(1), t));
  }

  // A barrier cannot appear inside the output guard: edge blocks still
  // require all their threads to cooperate in loading each reduction tile.
  void writeResult(Value *row, Value *col, Value *acc) {
    auto active = BasicBlock::Create(ctx, "active", fn);
    auto done = BasicBlock::Create(ctx, "next", fn);
    b.CreateCondBr(b.CreateAnd(inside(row, s.m), inside(col, s.n)), active,
                   done);
    b.SetInsertPoint(active);
    auto idx = index(row, s.n, col);
    auto value = acc ? acc : load(x, idx);
    if (k.op == Op::Fused || k.op == Op::Bias)
      value = b.CreateFAdd(value, load(bias, col));
    if (k.op == Op::Fused || k.op == Op::Gelu)
      value = gelu(value);
    store(out, idx, value);
    b.CreateBr(done);
    b.SetInsertPoint(done);
  }

  void matmul() {
    const auto [r, c] = k.tile;
    int bm = r * threads, bn = c * threads;
    auto sa = shared("lhs", bm * threads), sb = shared("rhs", threads * bn);
    auto entry = b.GetInsertBlock();
    auto loop = BasicBlock::Create(ctx, "reduce", fn);
    auto exit = BasicBlock::Create(ctx, "epilogue", fn);
    b.CreateBr(loop);
    b.SetInsertPoint(loop);
    auto start = b.CreatePHI(b.getInt32Ty(), 2, "k0");
    start->addIncoming(num(0), entry);
    std::vector<PHINode *> sums;
    for (int i = 0; i < r * c; i++) {
      auto phi = b.CreatePHI(fp, 2, "acc");
      phi->addIncoming(zero(), entry);
      sums.push_back(phi);
    }
    // Each 16x16 thread block stages a (16r x 16) and a (16 x 16c)
    // tile. The innermost thread dimension accesses contiguous columns.
    for (int i = 0; i < r; i++) {
      auto row = offset(baseRow, i * threads);
      auto v = masked(x, row, s.m, b.CreateAdd(start, tx), s.k);
      store(sa, index(offset(ty, i * threads), threads, tx), v);
    }
    for (int j = 0; j < c; j++) {
      auto col = offset(baseCol, j * threads);
      auto v = masked(weight, b.CreateAdd(start, ty), s.k, col, s.n);
      store(sb, index(ty, bn, offset(tx, j * threads)), v);
    }
    barrier();
    std::vector<Value *> acc(sums.begin(), sums.end());
    auto fma = Intrinsic::getDeclaration(&mod, Intrinsic::fma, {fp});
    for (int d = 0; d < threads; d++) {
      std::vector<Value *> left, right;
      for (int i = 0; i < r; i++)
        left.push_back(
            load(sa, index(offset(ty, i * threads), threads, num(d))));
      for (int j = 0; j < c; j++)
        right.push_back(load(sb, index(num(d), bn, offset(tx, j * threads))));
      for (int i = 0; i < r; i++)
        for (int j = 0; j < c; j++) {
          auto &a = acc[i * c + j];
          a = b.CreateCall(fma, {left[i], right[j], a});
        }
    }
    barrier();
    auto next = offset(start, threads);
    start->addIncoming(next, loop);
    for (int i = 0; i < r * c; i++)
      sums[i]->addIncoming(acc[i], loop);
    b.CreateCondBr(inside(next, s.k), loop, exit);
    b.SetInsertPoint(exit);
    for (int i = 0; i < r; i++)
      for (int j = 0; j < c; j++)
        writeResult(offset(baseRow, i * threads), offset(baseCol, j * threads),
                    acc[i * c + j]);
  }

public:
  Lowering(Module &m, Shape shape, const Kernel &kernel, bool cpu)
      : mod(m), ctx(m.getContext()), b(ctx), s(shape), k(kernel), host(cpu),
        fp(b.getFloatTy()) {}
  void build() {
    auto ptr = PointerType::get(ctx, host ? 0 : 1);
    auto type = FunctionType::get(b.getVoidTy(), {ptr, ptr, ptr, ptr}, false);
    fn = Function::Create(type, GlobalValue::ExternalLinkage, k.name, mod);
    if (!host)
      fn->setCallingConv(CallingConv::PTX_Kernel);
    x = fn->getArg(0);
    weight = fn->getArg(1);
    bias = fn->getArg(2);
    out = fn->getArg(3);
    x->setName("X");
    weight->setName("W");
    bias->setName("bias");
    out->setName("out");
    b.SetInsertPoint(BasicBlock::Create(ctx, "entry", fn));
    tx = coord(Intrinsic::nvvm_read_ptx_sreg_tid_x, 0);
    ty = coord(Intrinsic::nvvm_read_ptx_sreg_tid_y, 1);
    auto bx = coord(Intrinsic::nvvm_read_ptx_sreg_ctaid_x, 2);
    auto by = coord(Intrinsic::nvvm_read_ptx_sreg_ctaid_y, 3);
    baseRow = b.CreateAdd(scale(by, k.tile.rows * threads), ty);
    baseCol = b.CreateAdd(scale(bx, k.tile.cols * threads), tx);
    if (k.op == Op::Matmul || k.op == Op::Fused)
      matmul();
    else
      writeResult(baseRow, baseCol, nullptr);
    b.CreateRetVoid();
  }
};
} // namespace

void emit(const Plan &plan, const std::string &directory,
          const std::string &arch, bool host) {
  if (host) {
    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
  } else {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
  }
  std::string triple =
      host ? sys::getDefaultTargetTriple() : "nvptx64-nvidia-cuda";
  std::string error;
  auto target = TargetRegistry::lookupTarget(triple, error);
  if (!target)
    throw std::runtime_error(error);
  std::unique_ptr<TargetMachine> tm(target->createTargetMachine(
      triple, host ? "generic" : arch, host ? "" : "+ptx80", TargetOptions(),
      Reloc::PIC_));
  if (!tm)
    throw std::runtime_error("cannot initialize LLVM backend");
  LLVMContext ctx;
  Module mod("projection", ctx);
  mod.setTargetTriple(triple);
  mod.setDataLayout(tm->createDataLayout());
  for (const auto &k : plan.kernels)
    Lowering(mod, plan.shape, k, host).build();
  if (verifyModule(mod, &errs()))
    throw std::runtime_error("invalid LLVM module");
  std::error_code ec;
  {
    raw_fd_ostream ir(directory + (host ? "/host.ll" : "/device.ll"), ec,
                      sys::fs::OF_Text);
    if (ec)
      throw std::runtime_error(ec.message());
    mod.print(ir, nullptr);
    ir.close();
    if (ir.has_error())
      throw std::runtime_error("writing LLVM IR failed");
  }
  raw_fd_ostream os(directory + (host ? "/host.o" : "/kernels.ptx"), ec,
                    sys::fs::OF_None);
  if (ec)
    throw std::runtime_error(ec.message());
  {
    legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr,
                                host ? CodeGenFileType::ObjectFile
                                     : CodeGenFileType::AssemblyFile))
      throw std::runtime_error("unsupported LLVM output format");
    pm.run(mod);
  }
  os.close();
  if (os.has_error())
    throw std::runtime_error("writing machine code failed");
}
} // namespace forge
