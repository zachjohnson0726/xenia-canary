/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2013 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/cpu/ppc/ppc_frontend.h"

#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#include "xenia/base/atomic.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/mutex.h"
#include "xenia/base/utf8.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/ppc/ppc_emit.h"
#include "xenia/cpu/ppc/ppc_opcode_info.h"
#include "xenia/cpu/ppc/ppc_translator.h"
#include "xenia/cpu/processor.h"

DEFINE_string(trace_guest_functions, "",
              "Research aid: guest functions whose entry is logged with the "
              "caller and r3-r6, and whose returns are logged with r3, as a "
              "comma separated list of addresses or "
              "start-end ranges, e.g. \"82D10000-82D40000,82B79AE8\".",
              "CPU");
DEFINE_int32(trace_guest_functions_max_hits, 3,
             "How many entries of each traced guest function are logged.",
             "CPU");
DEFINE_int32(trace_guest_functions_skip_hits, 0,
             "How many entries (and returns) of each traced guest function "
             "are passed over before logging starts.",
             "CPU");

namespace xe {
namespace cpu {
namespace ppc {

void InitializeIfNeeded();
void CleanupOnShutdown();

void InitializeIfNeeded() {
  static bool has_initialized = false;
  if (has_initialized) {
    return;
  }
  has_initialized = true;

  RegisterEmitCategoryAltivec();
  RegisterEmitCategoryALU();
  RegisterEmitCategoryControl();
  RegisterEmitCategoryFPU();
  RegisterEmitCategoryMemory();

  atexit(CleanupOnShutdown);
}

void CleanupOnShutdown() {}

PPCFrontend::PPCFrontend(Processor* processor) : processor_(processor) {
  InitializeIfNeeded();
}

PPCFrontend::~PPCFrontend() {
  // Force cleanup now before we deinit.
  translator_pool_.Reset();
}

Memory* PPCFrontend::memory() const { return processor_->memory(); }

// Checks the state of the global lock and sets scratch to the current MSR
// value.
void CheckGlobalLock(PPCContext* ppc_context, void* arg0, void* arg1) {
  auto global_mutex = reinterpret_cast<global_mutex_type*>(arg0);
  auto global_lock_count = reinterpret_cast<int32_t*>(arg1);
  std::lock_guard<global_mutex_type> lock(*global_mutex);
  ppc_context->scratch = *global_lock_count ? 0 : 0x8000;
}

// Enters the global lock. Safe to recursion.
void EnterGlobalLock(PPCContext* ppc_context, void* arg0, void* arg1) {
  auto global_mutex = reinterpret_cast<global_mutex_type*>(arg0);
  auto global_lock_count = reinterpret_cast<int32_t*>(arg1);
  global_mutex->lock();
  xe::atomic_inc(global_lock_count);
}

// Leaves the global lock. Safe to recursion.
void LeaveGlobalLock(PPCContext* ppc_context, void* arg0, void* arg1) {
  auto global_mutex = reinterpret_cast<global_mutex_type*>(arg0);
  auto global_lock_count = reinterpret_cast<int32_t*>(arg1);
  auto new_lock_count = xe::atomic_dec(global_lock_count);
  assert_true(new_lock_count >= 0);
  global_mutex->unlock();
}

void SyscallHandler(PPCContext* ppc_context, void* arg0, void* arg1) {
  uint64_t syscall_number = ppc_context->r[0];
  switch (syscall_number) {
    default:
      assert_unhandled_case(syscall_number);
      XELOGE("Unhandled syscall {}!", syscall_number);
      break;
#pragma warning(suppress : 4065)
  }
}

// Logs an entry into a traced guest function. The function's address is
// passed in scratch.
void TraceGuestEntry(PPCContext* ppc_context, void* arg0, void* arg1) {
  static std::mutex hits_mutex;
  static std::unordered_map<uint32_t, int32_t> hits;
  const uint32_t address = static_cast<uint32_t>(ppc_context->scratch);
  int32_t hit;
  {
    std::lock_guard<std::mutex> lock(hits_mutex);
    hit = ++hits[address];
  }
  if (hit <= cvars::trace_guest_functions_skip_hits ||
      hit > cvars::trace_guest_functions_skip_hits +
                cvars::trace_guest_functions_max_hits) {
    return;
  }
  XELOGI(
      "Trace: {:08X} entry {} from {:08X} r3={:08X} r4={:08X} r5={:08X} "
      "r6={:08X}",
      address, hit, static_cast<uint32_t>(ppc_context->lr),
      static_cast<uint32_t>(ppc_context->r[3]),
      static_cast<uint32_t>(ppc_context->r[4]),
      static_cast<uint32_t>(ppc_context->r[5]),
      static_cast<uint32_t>(ppc_context->r[6]));
}

// Logs a traced guest function returning (at an unconditional blr) with r3.
// The function's address is passed in scratch.
void TraceGuestReturn(PPCContext* ppc_context, void* arg0, void* arg1) {
  static std::mutex hits_mutex;
  static std::unordered_map<uint32_t, int32_t> hits;
  const uint32_t address = static_cast<uint32_t>(ppc_context->scratch);
  int32_t hit;
  {
    std::lock_guard<std::mutex> lock(hits_mutex);
    hit = ++hits[address];
  }
  if (hit <= cvars::trace_guest_functions_skip_hits ||
      hit > cvars::trace_guest_functions_skip_hits +
                cvars::trace_guest_functions_max_hits) {
    return;
  }
  XELOGI("Trace: {:08X} return {} r3={:08X} to {:08X}", address, hit,
         static_cast<uint32_t>(ppc_context->r[3]),
         static_cast<uint32_t>(ppc_context->lr));
}

bool PPCFrontend::ShouldTraceGuestEntry(uint32_t address) const {
  for (const auto& range : trace_guest_ranges_) {
    if (address >= range.first && address <= range.second) {
      return true;
    }
  }
  return false;
}

bool PPCFrontend::Initialize() {
  for (const auto& entry : xe::utf8::split(cvars::trace_guest_functions, ",")) {
    const std::string text(entry);
    const size_t dash = text.find('-');
    const uint32_t first = static_cast<uint32_t>(
        std::strtoul(text.substr(0, dash).c_str(), nullptr, 16));
    const uint32_t last =
        dash == std::string::npos
            ? first
            : static_cast<uint32_t>(
                  std::strtoul(text.substr(dash + 1).c_str(), nullptr, 16));
    if (first && last >= first) {
      trace_guest_ranges_.emplace_back(first, last);
      XELOGI("Tracing guest function entries {:08X}-{:08X}", first, last);
    }
  }
  builtins_.trace_guest_entry = processor_->DefineBuiltin(
      "TraceGuestEntry", TraceGuestEntry, nullptr, nullptr);
  builtins_.trace_guest_return = processor_->DefineBuiltin(
      "TraceGuestReturn", TraceGuestReturn, nullptr, nullptr);

  void* arg0 = reinterpret_cast<void*>(&xe::global_critical_region::mutex());
  void* arg1 = reinterpret_cast<void*>(&builtins_.global_lock_count);
  builtins_.check_global_lock =
      processor_->DefineBuiltin("CheckGlobalLock", CheckGlobalLock, arg0, arg1);
  builtins_.enter_global_lock =
      processor_->DefineBuiltin("EnterGlobalLock", EnterGlobalLock, arg0, arg1);
  builtins_.leave_global_lock =
      processor_->DefineBuiltin("LeaveGlobalLock", LeaveGlobalLock, arg0, arg1);
  builtins_.syscall_handler = processor_->DefineBuiltin(
      "SyscallHandler", SyscallHandler, nullptr, nullptr);
  return true;
}

bool PPCFrontend::DeclareFunction(GuestFunction* function) {
  // chrispy: make sure we aren't declaring a function that is actually padding
  // data, this will mess up PPCScanner and is hard to debug wow, this halo
  // reach actually has branches into 0 opcodes, look into further
  // xenia_assert(*reinterpret_cast<const uint32_t*>(
  //                  this->memory()->TranslateVirtual(function->address())) !=
  //                  0);
  //  Could scan or something here.
  //  Could also check to see if it's a well-known function type and classify
  //  for later.
  //  Could also kick off a precompiler, since we know it's likely the function
  //  will be demanded soon.
  return true;
}

bool PPCFrontend::DefineFunction(GuestFunction* function,
                                 uint32_t debug_info_flags) {
  auto translator = translator_pool_.Allocate(this);
  bool result = translator->Translate(function, debug_info_flags);
  translator->Reset();
  translator_pool_.Release(translator);
  return result;
}

}  // namespace ppc
}  // namespace cpu
}  // namespace xe
