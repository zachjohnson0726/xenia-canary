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
#include <condition_variable>
#include <deque>
#include <mutex>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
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
