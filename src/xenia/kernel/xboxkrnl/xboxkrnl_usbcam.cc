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
#include <deque>
#include <mutex>
#include <thread>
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

std::mutex fake_camera_mutex;
std::deque<PendingFrameRead> fake_camera_reads;
std::atomic<bool> fake_camera_pump_started{false};

// Calls a request's completion routine (request, status, bytes) on the kernel
// dispatch thread, as the camera driver would on completion.
void CompleteCameraRequest(uint32_t request_ptr, uint32_t completion_routine,
                           uint32_t status, uint32_t bytes) {
  KernelState* state = kernel_state();
  if (!state || !completion_routine) {
    return;
  }
  state->Dispatch([request_ptr, completion_routine, status, bytes]() {
    XThread* thread = XThread::GetCurrentThread();
    if (!thread || !kernel_state()) {
      return;
    }
    uint64_t args[] = {request_ptr, status, bytes};
    kernel_state()->processor()->Execute(
        thread->thread_state(), completion_routine, args, xe::countof(args));
  });
}

// Fills and completes the oldest waiting read of each stream about 30 times a
// second.
void FakeCameraPump() {
  using namespace std::chrono_literals;
  uint32_t frame = 0;
  while (kernel_state()) {
    std::this_thread::sleep_for(33ms);
    std::vector<PendingFrameRead> ready;
    {
      std::lock_guard<std::mutex> lock(fake_camera_mutex);
      std::vector<uint32_t> served;
      for (auto it = fake_camera_reads.begin();
           it != fake_camera_reads.end();) {
        if (std::find(served.begin(), served.end(), it->stream) ==
            served.end()) {
          served.push_back(it->stream);
          ready.push_back(*it);
          it = fake_camera_reads.erase(it);
        } else {
          ++it;
        }
      }
    }
    const uint32_t bytes = static_cast<uint32_t>(cvars::nui_fake_frame_bytes);
    for (const auto& read : ready) {
      // Stream 2 carries depth, the others color.
      const uint8_t fill =
          static_cast<uint8_t>(read.stream == 2 ? cvars::nui_fake_depth_byte
                                                : cvars::nui_fake_color_byte);
      if (read.buffer && kernel_state()) {
        kernel_memory()->Fill(read.buffer, bytes, fill);
      }
      if (frame < 8) {
        XELOGI("Kinect: fake camera frame on stream {} into {:08X}",
               read.stream, read.buffer);
      }
      CompleteCameraRequest(read.request_ptr, read.completion_routine, 0,
                            bytes);
    }
    if (!ready.empty()) {
      ++frame;
    }
  }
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
  const uint32_t result = static_cast<uint32_t>(cvars::nui_pscam_result);
  XELOGI(
      "Kinect: PsCamDeviceRequest({:08X}) code {:02X} -> {:08X}, block "
      "{:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
      request_ptr.value(), code, result, uint32_t(request[1]),
      uint32_t(request[2]), uint32_t(request[3]), uint32_t(request[4]),
      uint32_t(request[5]), uint32_t(request[6]), uint32_t(request[7]),
      uint32_t(request[8]), uint32_t(request[9]));

  if (cvars::nui_fake_camera && result == 0) {
    const uint32_t completion_routine = request[5];
    if (code == 5) {
      {
        std::lock_guard<std::mutex> lock(fake_camera_mutex);
        fake_camera_reads.push_back(
            {request_ptr.value(), completion_routine, request[6], request[7]});
      }
      if (!fake_camera_pump_started.exchange(true)) {
        std::thread(FakeCameraPump).detach();
      }
    } else if (completion_routine) {
      CompleteCameraRequest(request_ptr.value(), completion_routine, 0, 0);
    }
  }
  return result;
}
DECLARE_XBOXKRNL_EXPORT1(PsCamDeviceRequest, kNone, kStub);

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

DECLARE_XBOXKRNL_EMPTY_REGISTER_EXPORTS(Usbcam);
