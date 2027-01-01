// Serve MLIR's own parser: each request is a JSON line and the text it gives
// the size of, each answer a JSON line and the operation tree as interned JSON,
// or the diagnostics.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include <iostream>
#include <string>

using namespace mlir;
namespace {
struct Writer {
  llvm::json::OStream J;
  AsmState &State;
  llvm::StringMap<unsigned> Ids;
  std::vector<StringRef> Strings;
  llvm::DenseMap<const void *, unsigned> Types, Places;

  unsigned id(StringRef S) {
    auto [It, New] = Ids.try_emplace(S, Strings.size());
    if (New)
      Strings.push_back(It->first());
    return It->second;
  }
  template <typename F> unsigned print(F Body) {
    llvm::SmallString<64> S;
    llvm::raw_svector_ostream OS(S);
    Body(OS);
    return id(S);
  }
  unsigned type(Type T) {
    auto [It, New] = Types.try_emplace(T.getAsOpaquePointer(), 0);
    if (New)
      It->second = print([&](raw_ostream &OS) { T.print(OS, State); });
    return It->second;
  }
  unsigned place(Location L) {
    auto [It, New] = Places.try_emplace(L.getAsOpaquePointer(), 0);
    if (New) {
      llvm::SmallString<64> S;
      llvm::raw_svector_ostream OS(S);
      LocationAttr(L).print(OS, State);
      StringRef R(S);
      R.consume_front("loc(");
      R.consume_back(")");
      It->second = id(R);
    }
    return It->second;
  }
  unsigned value(Value V) {
    return print([&](raw_ostream &OS) { V.printAsOperand(OS, State); });
  }
  unsigned label(Block *B) {
    llvm::SmallString<16> S;
    llvm::raw_svector_ostream OS(S);
    B->printAsOperand(OS, State);
    return id(StringRef(S).drop_front());
  }
  static bool bare(StringRef K) {
    return !K.empty() && (llvm::isAlpha(K[0]) || K[0] == '_') &&
           llvm::all_of(K.drop_front(), [](char C) {
             return llvm::isAlnum(C) || C == '_' || C == '$' || C == '.';
           });
  }
  unsigned attributes(ArrayRef<NamedAttribute> Attrs) {
    return print([&](raw_ostream &OS) {
      llvm::interleaveComma(Attrs, OS, [&](NamedAttribute A) {
        StringRef K = A.getName().strref();
        if (bare(K))
          OS << K;
        else {
          OS << '"';
          llvm::printEscapedString(K, OS);
          OS << '"';
        }
        if (!isa<UnitAttr>(A.getValue())) {
          OS << " = ";
          A.getValue().print(OS, State);
        }
      });
    });
  }
  template <typename R, typename F> void list(R &&Range, F Item) {
    J.array([&] {
      for (auto &&X : Range)
        J.value(Item(X));
    });
  }
  void op(Operation &O) {
    J.array([&] {
      J.value(id(O.getName().getStringRef()));
      list(O.getResults(), [&](Value V) { return value(V); });
      list(O.getOperands(), [&](Value V) { return value(V); });
      auto Props =
          dyn_cast_or_null<DictionaryAttr>(O.getPropertiesAsAttribute());
      J.value(
          attributes(Props ? Props.getValue() : ArrayRef<NamedAttribute>()));
      J.value(attributes(llvm::to_vector(O.getDiscardableAttrs())));
      list(O.getOperandTypes(), [&](Type T) { return type(T); });
      list(O.getResultTypes(), [&](Type T) { return type(T); });
      list(O.getSuccessors(), [&](Block *B) { return label(B); });
      J.value(place(O.getLoc()));
      J.array([&] {
        for (Region &R : O.getRegions())
          J.array([&] {
            for (Block &B : R)
              block(B);
          });
      });
    });
  }
  void block(Block &B) {
    J.array([&] {
      bool Plain =
          B.isEntryBlock() && !B.getNumArguments() && B.hasNoPredecessors();
      J.value(Plain ? id("") : label(&B));
      list(B.getArguments(), [&](Value V) { return value(V); });
      list(B.getArgumentTypes(), [&](Type T) { return type(T); });
      list(B.getArguments(),
           [&](BlockArgument A) { return place(A.getLoc()); });
      J.array([&] {
        for (Operation &O : B)
          op(O);
      });
    });
  }
};

void write(ModuleOp Module, Operation &Root, raw_ostream &OS) {
  OpPrintingFlags Flags;
  Flags.printGenericOpForm()
      .enableDebugInfo()
      .useLocalScope()
      .printLargeElementsAttrWithHex(-1);
  AsmState State(Module, Flags);
  Writer W{llvm::json::OStream(OS), State, {}, {}, {}, {}};
  W.J.array([&] {
    W.op(Root);
    W.J.array([&] {
      for (StringRef S : W.Strings)
        W.J.value(S);
    });
  });
}

bool answer(const llvm::json::Object &Request, std::string Text,
            DialectRegistry &Registry, std::string &Tree, std::string &Errors) {
  MLIRContext Context(Registry, MLIRContext::Threading::DISABLED);
  Context.allowUnregisteredDialects(
      Request.getBoolean("unregistered").value_or(false));
  llvm::raw_string_ostream ErrorStream(Errors), TreeStream(Tree);
  llvm::SourceMgr Sources;
  Sources.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBufferCopy(Text, "<stdin>"), SMLoc());
  SourceMgrDiagnosticHandler Handler(Sources, &Context, ErrorStream);
  ParserConfig Config(&Context, Request.getBoolean("verify").value_or(true));
  Block Top;
  if (failed(parseSourceFile(Sources, &Top, Config)))
    return false;
  bool Implicit = Request.getBoolean("module").value_or(false);
  if (!Implicit && !llvm::hasSingleElement(Top)) {
    ErrorStream << "expected one top-level operation";
    return false;
  }
  // Values are named within a module, so any other operation is put in one.
  OwningOpRef<ModuleOp> Module;
  bool Added = !llvm::hasSingleElement(Top) || !isa<ModuleOp>(Top.front());
  bool Wrapped = Added && !Implicit;
  if (Added) {
    Module = ModuleOp::create(UnknownLoc::get(&Context));
    auto &Body = Module->getBody()->getOperations();
    Body.splice(Body.end(), Top.getOperations());
    if (Implicit && Config.shouldVerifyAfterParse() && failed(verify(*Module)))
      return false;
  } else {
    Module = cast<ModuleOp>(Top.front());
    Top.front().remove();
  }
  if (auto Pipeline = Request.getString("pipeline")) {
    auto Passes = parsePassPipeline(*Pipeline, ErrorStream);
    if (failed(Passes))
      return false;
    PassManager Manager(&Context, Passes->getOpAnchorName());
    static_cast<OpPassManager &>(Manager) = std::move(*Passes);
    if (failed(Manager.run(*Module)))
      return false;
  }
  if (Wrapped && !llvm::hasSingleElement(*Module->getBody())) {
    ErrorStream << "the passes leave no single operation";
    return false;
  }
  write(*Module, Wrapped ? Module->getBody()->front() : **Module, TreeStream);
  return true;
}
} // namespace

int main() {
  DialectRegistry Registry;
  Registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                  func::FuncDialect, LLVM::LLVMDialect, memref::MemRefDialect,
                  scf::SCFDialect, ub::UBDialect>();
  registerTransformsPasses();
  std::ios::sync_with_stdio(false);
  for (std::string Line; std::getline(std::cin, Line);) {
    auto Request = llvm::json::parse(Line);
    if (!Request) {
      llvm::errs() << llvm::toString(Request.takeError()) << "\n";
      return 1;
    }
    auto *Fields = Request->getAsObject();
    auto Size = Fields ? Fields->getInteger("size") : std::nullopt;
    if (!Size || *Size < 0)
      return 1;
    std::string Text(*Size, 0), Tree, Errors;
    if (!std::cin.read(Text.data(), *Size))
      return 1;
    bool Ok = answer(*Fields, std::move(Text), Registry, Tree, Errors);
    const std::string &Body = Ok ? Tree : Errors;
    llvm::outs() << llvm::json::Value(llvm::json::Object{
                        {"ok", Ok}, {"size", int64_t(Body.size())}})
                 << "\n"
                 << Body;
    llvm::outs().flush();
  }
}
