/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/xbox.h"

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

// The Kinect camera request channel. Kinect titles link the NUI runtime
// statically; it talks to the camera through this export. Its one argument is
// a request block whose first word is the request code; request 0 asks for
// the camera state, which comes back in the second word.
dword_result_t PsCamDeviceRequest_entry(dword_t request_ptr) {
  auto request =
      kernel_memory()->TranslateVirtual<xe::be<uint32_t>*>(request_ptr.value());
  const uint32_t code = request ? uint32_t(request[0]) : 0xFFFFFFFF;
  if (request && code == 0 && cvars::nui_pscam_state >= 0) {
    request[1] = static_cast<uint32_t>(cvars::nui_pscam_state);
  }
  const uint32_t result = static_cast<uint32_t>(cvars::nui_pscam_result);
  if (request) {
    XELOGI(
        "Kinect: PsCamDeviceRequest({:08X}) code {:02X} -> {:08X}, block "
        "{:08X} {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
        request_ptr.value(), code, result, uint32_t(request[1]),
        uint32_t(request[2]), uint32_t(request[3]), uint32_t(request[4]),
        uint32_t(request[5]), uint32_t(request[6]), uint32_t(request[7]));
  }
  return result;
}
DECLARE_XBOXKRNL_EXPORT1(PsCamDeviceRequest, kNone, kStub);

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

DECLARE_XBOXKRNL_EMPTY_REGISTER_EXPORTS(Usbcam);
