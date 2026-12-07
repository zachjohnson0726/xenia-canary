/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/string_util.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/kernel/xthread.h"
#include "xenia/xbox.h"

DEFINE_bool(
    nui_fake_camera, false,
    "Kinect research: answer PsCamDeviceRequest like a connected Kinect "
    "camera. Requests with a completion routine are completed, and "
    "frame reads (request 5) are filled and completed at about 30 fps.",
    "Kinect");
DEFINE_int32(nui_fake_frame_bytes, 0x96000,
             "Kinect research: byte count the fake camera reports for each "
             "frame (640x480 at 2 bytes per pixel).",
             "Kinect");
DEFINE_int32(nui_fake_color_byte, 0x80,
             "Kinect research: byte the fake camera fills color frames with.",
             "Kinect");
DEFINE_int32(nui_fake_depth_byte, 0x00,
             "Kinect research: byte the fake camera fills depth frames with.",
             "Kinect");
DEFINE_int32(nui_fake_depth_value, -1,
             "Kinect research: 16-bit value the fake camera fills every depth "
             "pixel with, or -1 to use nui_fake_depth_byte for every byte.",
             "Kinect");
DEFINE_bool(nui_fake_depth_little_endian, false,
            "Kinect research: store nui_fake_depth_value little-endian "
            "instead of big-endian.",
            "Kinect");
DEFINE_string(nui_skeleton_function, "",
              "Kinect research: guest address of the title's "
              "NuiSkeletonGetNextFrame (hex, e.g. 82D26768 for Kinect "
              "Adventures). Xenia then answers it itself.",
              "Kinect");
DEFINE_bool(nui_fake_skeleton, false,
            "Kinect research: with nui_skeleton_function, report one tracked "
            "player standing about 2 m away and waving.",
            "Kinect");
DEFINE_int32(nui_pscam_state, -1,
             "Kinect research: camera state PsCamDeviceRequest reports for "
             "request 0. -1, the default, leaves the state untouched.",
             "Kinect");
DEFINE_int32(nui_pscam_result, 0,
             "Kinect research: value PsCamDeviceRequest returns. Every call is "
             "logged with its arguments.",
             "Kinect");

namespace xe {
namespace kernel {
namespace xboxkrnl {

dword_result_t XUsbcamCreate_entry(dword_t buffer,
                                   dword_t buffer_size,  // 0x4B000 640x480?
                                   lpdword_t handle_out) {
  // This function should return success.
  // It looks like it only allocates space for usbcam support.
  // returning error code might cause games to initialize incorrectly.
  // "Carcassonne" initalization function checks for result from this
  // function. If value is different than 0 instead of loading
  // rest of the game it returns from initalization function and tries
  // to run game normally which causes crash, due to uninitialized data.
  return X_STATUS_SUCCESS;
}
DECLARE_XBOXKRNL_EXPORT1(XUsbcamCreate, kNone, kStub);

enum class XUsbCamState : uint32_t {
  CamNotConnected = 0x00000000,
  CamInitilizied = 0x00000001,
  CamConnected = 0x00000002,
};

dword_result_t XUsbcamGetState_entry() {
  return static_cast<uint32_t>(XUsbCamState::CamNotConnected);
}
DECLARE_XBOXKRNL_EXPORT1(XUsbcamGetState, kNone, kStub);

namespace {

// A frame read (request 5) waiting for the fake camera to fill it.
struct PendingFrameRead {
  uint32_t request_ptr;
  uint32_t completion_routine;
  uint32_t stream;
  uint32_t buffer;
};

// A completion routine call (request, status, bytes) the camera owes.
struct PendingCompletion {
  uint32_t request_ptr;
  uint32_t completion_routine;
  uint32_t status;
  uint32_t bytes;
};

std::mutex fake_camera_mutex;
std::condition_variable fake_camera_cond;
std::deque<PendingFrameRead> fake_camera_reads;
std::deque<PendingCompletion> fake_camera_completions;
object_ref<XHostThread> fake_camera_thread;

// The fake camera's thread. It lives in the title process, like the camera
// driver's completions would appear to the title, and calls completion routines
// there: owed ones at once, frame reads filled about 30 times a second.
int FakeCameraMain() {
  using namespace std::chrono_literals;
  XThread* thread = XThread::GetCurrentThread();
  auto next_frame = std::chrono::steady_clock::now() + 33ms;
  uint32_t frame = 0;
  while (true) {
    std::vector<PendingCompletion> calls;
    {
      std::unique_lock<std::mutex> lock(fake_camera_mutex);
      fake_camera_cond.wait_until(
          lock, next_frame, [] { return !fake_camera_completions.empty(); });
      calls.assign(fake_camera_completions.begin(),
                   fake_camera_completions.end());
      fake_camera_completions.clear();
      if (std::chrono::steady_clock::now() >= next_frame) {
        next_frame += 33ms;
        const uint32_t bytes =
            static_cast<uint32_t>(cvars::nui_fake_frame_bytes);
        std::vector<uint32_t> served;
        for (auto it = fake_camera_reads.begin();
             it != fake_camera_reads.end();) {
          if (std::find(served.begin(), served.end(), it->stream) !=
              served.end()) {
            ++it;
            continue;
          }
          served.push_back(it->stream);
          // Stream 2 carries depth, the others color.
          const uint8_t fill = static_cast<uint8_t>(
              it->stream == 2 ? cvars::nui_fake_depth_byte
                              : cvars::nui_fake_color_byte);
          if (it->buffer) {
            if (it->stream == 2 && cvars::nui_fake_depth_value >= 0) {
              const uint16_t value =
                  static_cast<uint16_t>(cvars::nui_fake_depth_value);
              const uint8_t pair[2] = {
                  static_cast<uint8_t>(
                      cvars::nui_fake_depth_little_endian ? value : value >> 8),
                  static_cast<uint8_t>(cvars::nui_fake_depth_little_endian
                                           ? value >> 8
                                           : value)};
              uint8_t* pixels = kernel_memory()->TranslateVirtual(it->buffer);
              for (uint32_t i = 0; i + 1 < bytes; i += 2) {
                pixels[i] = pair[0];
                pixels[i + 1] = pair[1];
              }
            } else {
              kernel_memory()->Fill(it->buffer, bytes, fill);
            }
          }
          if (frame < 8) {
            XELOGI("Kinect: fake camera frame on stream {} into {:08X}",
                   it->stream, it->buffer);
          }
          calls.push_back({it->request_ptr, it->completion_routine, 0, bytes});
          it = fake_camera_reads.erase(it);
        }
        if (!served.empty()) {
          ++frame;
        }
      }
    }
    for (const auto& call : calls) {
      uint64_t args[] = {call.request_ptr, call.status, call.bytes};
      kernel_state()->processor()->Execute(thread->thread_state(),
                                           call.completion_routine, args,
                                           xe::countof(args));
    }
  }
  return 0;
}

void StartFakeCamera() {
  static std::once_flag started;
  std::call_once(started, [] {
    fake_camera_thread = object_ref<XHostThread>(
        new XHostThread(kernel_state(), 64 * 1024, 0, FakeCameraMain,
                        kernel_state()->GetTitleProcess()));
    fake_camera_thread->set_can_debugger_suspend(true);
    fake_camera_thread->set_name("Kinect Camera");
    fake_camera_thread->Create();
  });
}

}  // namespace

namespace {

// NUI_SKELETON_FRAME as the title sees it: a 0x30 byte header followed by six
// 0x1C0 byte NUI_SKELETON_DATA, big-endian.
constexpr uint32_t kSkeletonFrameSize = 0xAB0;
constexpr uint32_t kSkeletonDataOffset = 0x30;
constexpr uint32_t kSkeletonDataSize = 0x1C0;
constexpr uint32_t kSkeletonJointCount = 20;

void StoreBE32(uint8_t* base, uint32_t offset, uint32_t value) {
  xe::store_and_swap<uint32_t>(base + offset, value);
}
void StoreBEFloat(uint8_t* base, uint32_t offset, float value) {
  xe::store_and_swap<float>(base + offset, value);
}
void StoreVector(uint8_t* base, uint32_t offset, float x, float y, float z,
                 float w) {
  StoreBEFloat(base, offset + 0, x);
  StoreBEFloat(base, offset + 4, y);
  StoreBEFloat(base, offset + 8, z);
  StoreBEFloat(base, offset + 12, w);
}

// A player standing about 2.2 m from the sensor, one hand raised and waving,
// in skeleton space (meters; y up, z away from the sensor).
void FillFakeSkeleton(uint8_t* skeleton, uint32_t frame_number) {
  const float wave = 0.12f * std::sin(frame_number * 0.25f);
  const float z = 2.2f;
  static const float kJoints[kSkeletonJointCount][3] = {
      {0.0f, 0.05f, 0.0f},      // Hip center.
      {0.0f, 0.15f, 0.0f},      // Spine.
      {0.0f, 0.55f, 0.0f},      // Shoulder center.
      {0.0f, 0.75f, 0.0f},      // Head.
      {-0.18f, 0.50f, 0.0f},    // Shoulder left.
      {-0.25f, 0.25f, 0.0f},    // Elbow left.
      {-0.28f, 0.02f, 0.0f},    // Wrist left.
      {-0.29f, -0.05f, 0.0f},   // Hand left.
      {0.18f, 0.50f, 0.0f},     // Shoulder right.
      {0.32f, 0.62f, 0.0f},     // Elbow right.
      {0.35f, 0.86f, 0.0f},     // Wrist right (waves).
      {0.37f, 0.94f, 0.0f},     // Hand right (waves).
      {-0.10f, -0.02f, 0.0f},   // Hip left.
      {-0.11f, -0.40f, 0.0f},   // Knee left.
      {-0.11f, -0.75f, 0.0f},   // Ankle left.
      {-0.11f, -0.80f, -0.1f},  // Foot left.
      {0.10f, -0.02f, 0.0f},    // Hip right.
      {0.11f, -0.40f, 0.0f},    // Knee right.
      {0.11f, -0.75f, 0.0f},    // Ankle right.
      {0.11f, -0.80f, -0.1f},   // Foot right.
  };
  StoreBE32(skeleton, 0x00, 2);           // NUI_SKELETON_TRACKED.
  StoreBE32(skeleton, 0x04, 1);           // Tracking ID.
  StoreBE32(skeleton, 0x08, 0xFFFFFFFF);  // Enrollment index: none.
  StoreBE32(skeleton, 0x0C, 0xFF);        // User index: none.
  StoreVector(skeleton, 0x10, kJoints[0][0], kJoints[0][1], z, 1.0f);
  for (uint32_t i = 0; i < kSkeletonJointCount; ++i) {
    float x = kJoints[i][0];
    if (i == 10 || i == 11) {
      x += wave;
    }
    StoreVector(skeleton, 0x20 + i * 16, x, kJoints[i][1], z + kJoints[i][2],
                1.0f);
    StoreBE32(skeleton, 0x160 + i * 4, 2);  // Joint tracked.
  }
}

// Replaces the title's NuiSkeletonGetNextFrame(timeout_ms, frame): delivers a
// frame about every 33 ms, waiting up to the timeout for the next one.
void NuiSkeletonGetNextFrameOverride(cpu::ppc::PPCContext* ppc_context,
                                     void* arg0, void* arg1) {
  using namespace std::chrono;
  static std::mutex mutex;
  static steady_clock::time_point last_frame;
  static uint32_t frame_number = 0;

  const uint32_t timeout_ms = static_cast<uint32_t>(ppc_context->r[3]);
  const uint32_t frame_ptr = static_cast<uint32_t>(ppc_context->r[4]);
  if (!frame_ptr) {
    ppc_context->r[3] = 0x80070057;  // E_INVALIDARG.
    return;
  }
  std::unique_lock<std::mutex> lock(mutex);
  const auto next_frame = last_frame + milliseconds(33);
  auto now = steady_clock::now();
  if (now < next_frame) {
    if (timeout_ms != 0xFFFFFFFF &&
        now + milliseconds(timeout_ms) < next_frame) {
      ppc_context->r[3] = 0x8000000A;  // E_PENDING: no frame in time.
      return;
    }
    std::this_thread::sleep_until(next_frame);
    now = steady_clock::now();
  }
  last_frame = now;
  ++frame_number;

  uint8_t* frame = kernel_memory()->TranslateVirtual<uint8_t*>(frame_ptr);
  std::memset(frame, 0, kSkeletonFrameSize);
  const uint64_t timestamp_ms = uint64_t(frame_number) * 33;
  xe::store_and_swap<uint64_t>(frame + 0x00, timestamp_ms);
  StoreBE32(frame, 0x08, frame_number);
  StoreBE32(frame, 0x0C, 0);
  StoreVector(frame, 0x10, 0.0f, 1.0f, 0.0f, 0.8f);  // Floor clip plane.
  StoreVector(frame, 0x20, 0.0f, 1.0f, 0.0f, 0.0f);  // Normal to gravity.
  if (cvars::nui_fake_skeleton) {
    FillFakeSkeleton(frame + kSkeletonDataOffset, frame_number);
  }
  if (frame_number <= 3) {
    XELOGI("Kinect: skeleton frame {} into {:08X}{}", frame_number, frame_ptr,
           cvars::nui_fake_skeleton ? " (fake player)" : "");
  }
  ppc_context->r[3] = 0;  // S_OK.
}

void RegisterNuiOverrides() {
  static std::once_flag registered;
  std::call_once(registered, [] {
    if (cvars::nui_skeleton_function.empty()) {
      return;
    }
    const uint32_t address = static_cast<uint32_t>(
        std::strtoul(cvars::nui_skeleton_function.c_str(), nullptr, 16));
    if (!address) {
      return;
    }
    auto processor = kernel_state()->processor();
    processor->OverrideGuestFunction(
        address, processor->DefineBuiltin("NuiSkeletonGetNextFrame",
                                          NuiSkeletonGetNextFrameOverride,
                                          nullptr, nullptr));
    XELOGI("Kinect: answering NuiSkeletonGetNextFrame at {:08X}", address);
  });
}

}  // namespace

// The Kinect camera request channel. Kinect titles link the NUI runtime
// statically; it talks to the camera through this export. Its one argument is
// a request block: word 0 is the request code, word 5 an optional completion
// routine called as (request, status, bytes). Request 0 asks for the camera
// state, which comes back in word 1. Request 5 reads a frame of stream word 6
// into the buffer at word 7.
dword_result_t PsCamDeviceRequest_entry(dword_t request_ptr) {
  auto request =
      kernel_memory()->TranslateVirtual<xe::be<uint32_t>*>(request_ptr.value());
  if (!request) {
    return X_STATUS_INVALID_PARAMETER;
  }
  RegisterNuiOverrides();
  const uint32_t code = request[0];
  if (code == 0) {
    if (cvars::nui_pscam_state >= 0) {
      request[1] = static_cast<uint32_t>(cvars::nui_pscam_state);
    } else if (cvars::nui_fake_camera) {
      request[1] = 2;  // Ready.
    }
  }
  uint32_t result = static_cast<uint32_t>(cvars::nui_pscam_result);
  // Word 5 is only a completion routine on requests that take one; the state
  // request (0) leaves other values there.
  uint32_t completion_routine = request[5];
  if (code == 0 || completion_routine < 0x82000000 ||
      completion_routine >= 0x90000000 || (completion_routine & 3)) {
    completion_routine = 0;
  }
  // Like an I/O request: a request whose completion routine will run later
  // returns STATUS_PENDING. Returning success instead tells the caller it is
  // already done, and it reuses the request block.
  const bool fake = cvars::nui_fake_camera && result == 0;
  if (fake && completion_routine) {
    result = X_STATUS_PENDING;
  }
  XELOGI(
      "Kinect: PsCamDeviceRequest({:08X}) code {:02X} -> {:08X}, block "
      "{:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
      request_ptr.value(), code, result, uint32_t(request[1]),
      uint32_t(request[2]), uint32_t(request[3]), uint32_t(request[4]),
      uint32_t(request[5]), uint32_t(request[6]), uint32_t(request[7]),
      uint32_t(request[8]), uint32_t(request[9]));

  if (fake) {
    {
      std::lock_guard<std::mutex> lock(fake_camera_mutex);
      if (code == 5 && completion_routine) {
        fake_camera_reads.push_back(
            {request_ptr.value(), completion_routine, request[6], request[7]});
      } else if (completion_routine) {
        fake_camera_completions.push_back(
            {request_ptr.value(), completion_routine, 0, 0});
      }
    }
    fake_camera_cond.notify_all();
    StartFakeCamera();
  }
  return result;
}
DECLARE_XBOXKRNL_EXPORT1(PsCamDeviceRequest, kNone, kStub);

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

DECLARE_XBOXKRNL_EMPTY_REGISTER_EXPORTS(Usbcam);
