// selfacq.cpp: LLVM pass plugin for the device side of a HIP build (gfx10/gfx11). Every AMDGPU kernel invalidates its
// own vector L0, GL1 and scalar caches before its first memory access, so its AQL packet may skip the command
// processor's acquire fence (an agent-scope acquire costs ~0.7-1 us per kernel on a 7900 XTX).
//
// The invalidation is one asm statement at the top of the kernel. An asm cannot by itself stop the backend from issuing a
// load earlier, so every value a kernel can reach memory through - its arguments, the mutable globals it names and the
// dispatch / kernarg / queue pointers - passes through an empty asm placed after it, and the rest of the kernel uses only
// those copies: each address then depends on the invalidation. Constant globals the host never writes and LDS cannot be
// stale and stay as they are. A module whose kernels were all handled exports __strata_selfacq; the runtime drops the acquire only for kernels of
// such a code object.
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/PassPlugin.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include <vector>

using namespace llvm;

namespace {
constexpr unsigned kLocalAS = 3;  // LDS
const char* const kInvalidate = "s_dcache_inv\n\tbuffer_gl0_inv\n\tbuffer_gl1_inv\n\ts_waitcnt lgkmcnt(0)";

bool launderable(Type* t) {
  if (t->isPointerTy()) return t->getPointerAddressSpace() != kLocalAS;
  return t->isIntegerTy(32) || t->isIntegerTy(64);
}

bool isRootIntrinsic(const Instruction& I) {
  const auto* II = dyn_cast<IntrinsicInst>(&I);
  if (!II) return false;
  switch (II->getIntrinsicID()) {
  case Intrinsic::amdgcn_implicitarg_ptr:
  case Intrinsic::amdgcn_dispatch_ptr:
  case Intrinsic::amdgcn_queue_ptr:
  case Intrinsic::amdgcn_kernarg_segment_ptr:
  case Intrinsic::amdgcn_implicit_buffer_ptr:
    return true;
  default:
    return false;
  }
}

void collectGlobals(Value* v, SmallPtrSetImpl<GlobalVariable*>& out, SmallPtrSetImpl<Constant*>& seen) {
  if (auto* gv = dyn_cast<GlobalVariable>(v)) {
    // a __constant__ variable is "constant" to the kernel, but the host rewrites it between launches
    if (gv->getAddressSpace() != kLocalAS && (!gv->isConstant() || gv->isExternallyInitialized())) out.insert(gv);
    return;
  }
  if (auto* c = dyn_cast<Constant>(v)) {
    if (isa<GlobalValue>(c) || !seen.insert(c).second) return;
    for (Value* op : c->operands()) collectGlobals(op, out, seen);
  }
}

// one kernel; false: something still reaches memory without passing the invalidation
bool handle(Function& F) {
  SmallPtrSet<GlobalVariable*, 16> globals;
  SmallPtrSet<Constant*, 32> seen;
  std::vector<Instruction*> roots;
  for (Instruction& I : instructions(F)) {
    for (Value* op : I.operands()) collectGlobals(op, globals, seen);
    if (isRootIntrinsic(I)) roots.push_back(&I);
  }
  if (!globals.empty()) {
    SmallVector<Constant*, 16> cs(globals.begin(), globals.end());
    convertUsersOfConstantsToInstructions(cs, &F, /*RemoveDeadConstants=*/false);
  }
  BasicBlock& entry = F.getEntryBlock();
  IRBuilder<> B(&*entry.getFirstNonPHIOrDbgOrAlloca());
  LLVMContext& ctx = F.getContext();
  // the root intrinsics are free of side effects: they move to the top, ahead of the invalidation
  for (Instruction* I : roots) I->moveBefore(B.GetInsertPoint());
  B.SetInsertPoint(&*entry.getFirstNonPHIOrDbgOrAlloca());
  if (!roots.empty()) B.SetInsertPoint(roots.back()->getNextNode());
  B.CreateCall(InlineAsm::get(FunctionType::get(Type::getVoidTy(ctx), false), kInvalidate, "", true));
  auto launder = [&](Value* v) -> Instruction* {
    FunctionType* ft = FunctionType::get(v->getType(), {v->getType()}, false);
    return B.CreateCall(InlineAsm::get(ft, "", "=s,0", true), {v});
  };
  for (Argument& A : F.args()) {
    if (!launderable(A.getType()) || A.use_empty()) continue;
    Instruction* L = launder(&A);
    A.replaceUsesWithIf(L, [&](Use& U) { return U.getUser() != L; });
  }
  for (Instruction* I : roots) {
    Instruction* L = launder(I);
    I->replaceUsesWithIf(L, [&](Use& U) { return U.getUser() != L; });
  }
  for (GlobalVariable* gv : globals) {
    Instruction* L = launder(gv);
    gv->replaceUsesWithIf(L, [&](Use& U) {
      auto* in = dyn_cast<Instruction>(U.getUser());
      return in != nullptr && in != L && in->getFunction() == &F;
    });
  }
  // check: no instruction of F names a mutable global, an argument or a root except through the copies
  bool ok = true;
  for (Instruction& I : instructions(F)) {
    const auto* call = dyn_cast<CallInst>(&I);
    if (call && call->isInlineAsm()) continue;
    for (Value* op : I.operands()) {
      SmallPtrSet<GlobalVariable*, 4> left;
      SmallPtrSet<Constant*, 16> s2;
      collectGlobals(op, left, s2);
      if (!left.empty()) ok = false;
      if (auto* a = dyn_cast<Argument>(op); a && launderable(a->getType())) ok = false;
    }
    if (isRootIntrinsic(I) && !I.hasOneUse()) ok = false;
  }
  if (!ok) errs() << "selfacq: " << F.getName() << ": a memory root escaped the invalidation\n";
  return ok;
}

struct SelfAcquire : PassInfoMixin<SelfAcquire> {
  PreservedAnalyses run(Module& M, ModuleAnalysisManager&) {
    if (M.getTargetTriple().getArch() != Triple::amdgcn) return PreservedAnalyses::all();
    if (M.getNamedGlobal("__strata_selfacq")) return PreservedAnalyses::all();  // already done (LTO runs it twice)
    int kernels = 0;
    bool all = true;
    for (Function& F : M) {
      if (F.isDeclaration() || F.getCallingConv() != CallingConv::AMDGPU_KERNEL) continue;
      all = handle(F) && all;
      ++kernels;
    }
    if (kernels > 0 && all) {
      auto* i32 = Type::getInt32Ty(M.getContext());
      auto* gv = new GlobalVariable(M, i32, true, GlobalValue::WeakODRLinkage, ConstantInt::get(i32, 1),
                                    "__strata_selfacq", nullptr, GlobalValue::NotThreadLocal, 1);
      gv->setVisibility(GlobalValue::ProtectedVisibility);
      appendToUsed(M, {gv});
    }
    return PreservedAnalyses::none();
  }
};
}  // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "SelfAcquire", "1", [](PassBuilder& PB) {
            PB.registerOptimizerLastEPCallback(
                [](ModulePassManager& MPM, OptimizationLevel, ThinOrFullLTOPhase) { MPM.addPass(SelfAcquire()); });
          }};
}
