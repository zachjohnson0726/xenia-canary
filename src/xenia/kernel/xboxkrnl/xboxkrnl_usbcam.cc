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
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/memory.h"
#include "xenia/base/platform.h"
#include "xenia/base/string_util.h"
#include "xenia/cpu/ppc/ppc_context.h"
#include "xenia/cpu/processor.h"
#include "xenia/gpu/xenos.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/kernel/util/shim_utils.h"
#include "xenia/kernel/xboxkrnl/xboxkrnl_private.h"
#include "xenia/kernel/xevent.h"
#include "xenia/kernel/xthread.h"
#include "xenia/xbox.h"

#ifdef XE_PLATFORM_WIN32
// clang-format off
#include "xenia/base/platform_win.h"
#include <WS2tcpip.h>
#include <WinSock2.h>
// clang-format on
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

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
DEFINE_int32(nui_skeleton_udp_port, 0,
             "Kinect research: UDP port on 127.0.0.1 where a skeleton tracker "
             "(the Kinect webcam tool) sends joints. 0 turns it off. Its "
             "skeleton replaces the fake player while it is sending.",
             "Kinect");
DEFINE_string(
    nui_depth_frame_function, "",
    "Kinect research: guest address of the title's helper that fetches "
    "a NUI image frame (hex, 82A545B8 for Kinect Adventures). Xenia "
    "then draws the player from the skeleton into each depth frame, "
    "with player index 1, so the depth picture matches the skeleton.",
    "Kinect");
DEFINE_int32(
    nui_depth_background_mm, 3500,
    "Kinect research: distance in millimeters of the empty room behind "
    "the player in drawn depth frames.",
    "Kinect");
DEFINE_int32(nui_force_skeleton_mode, -1,
             "Kinect research: Kinect Adventures only. Value written to the "
             "title's skeleton processing mode (83AB9FA8) before each skeleton "
             "frame: 2 runs its per-player step, 1 NuiTransformSmooth, 0 "
             "nothing. -1 leaves it alone. The mode and player slot are logged "
             "when they change.",
             "Kinect");
DEFINE_bool(nui_depth_draw, true,
            "Kinect research: with nui_depth_frame_function, draw the player "
            "into depth frames. Off only logs what the title's NUI code made "
            "of the camera data.",
            "Kinect");
DEFINE_string(
    nui_tracking_enable_function, "",
    "Kinect research: guest address of the title's "
    "NuiSkeletonTrackingEnable(event, flags) (hex, 82D26620 for Kinect "
    "Adventures, 82A69EC0 for Kinect Sports: Season Two). Xenia then "
    "keeps the title's 'skeleton ready' event and sets it 30 times a "
    "second, as the NUI tracker would.",
    "Kinect");
DEFINE_string(nui_image_frame_function, "",
              "Kinect research: guest address of the title's "
              "NuiImageStreamGetNextFrame(stream, timeout, frame) (hex, "
              "82D28FB8 for Kinect Adventures, 82A68650 for Kinect Sports: "
              "Season Two). Xenia then draws the player from the skeleton, "
              "with player index 1, into every depth frame it returns.",
              "Kinect");
DEFINE_bool(
    nui_synthesize_depth_frames, false,
    "Kinect research: answer the title's NuiImageStreamGetNextFrame "
    "(nui_image_frame_function) with depth frames Xenia makes from the "
    "skeleton (and plain color frames), for titles whose NUI never finishes "
    "a camera frame. Needs "
    "nui_image_stream_open_function and nui_image_release_function.",
    "Kinect");
DEFINE_int32(nui_dump_threads_seconds, 0,
             "Kinect research: every this many seconds, log each game thread's "
             "return address and guest call stack, to see what a stuck game "
             "waits on. 0 is off.",
             "Kinect");
DEFINE_string(nui_image_stream_open_function, "",
              "Kinect research: guest address of the title's NuiImageStreamOpen"
              "(type, resolution, flags, limit, event, handle) (hex, 82A69290 "
              "for Kinect Sports: Season Two).",
              "Kinect");
DEFINE_string(nui_image_release_function, "",
              "Kinect research: guest address of the title's "
              "NuiImageStreamReleaseFrame(stream, frame) (hex, 82A68978 for "
              "Kinect Sports: Season Two).",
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
  uint32_t size;  // The request's buffer size.
};

// A completion routine call (request, status, bytes) the camera owes.
struct PendingCompletion {
  uint32_t request_ptr;
  uint32_t completion_routine;
  uint32_t status;
  uint32_t bytes;
};

// The title's "next skeleton frame" event from NuiSkeletonTrackingEnable.
std::atomic<uint32_t> skeleton_ready_event{0};

void SignalSkeletonReady() {
  const uint32_t handle = skeleton_ready_event.load();
  if (!handle) {
    return;
  }
  auto event = kernel_state()->object_table()->LookupObject<XEvent>(handle);
  if (event) {
    event->Set(0, false);
  }
}

void SignalImageStreamEvents();

std::mutex fake_camera_mutex;
std::condition_variable fake_camera_cond;
std::deque<PendingFrameRead> fake_camera_reads;
std::deque<PendingCompletion> fake_camera_completions;
object_ref<XHostThread> fake_camera_thread;

// Logs every game thread's guest call stack (return addresses), for finding
// what a stuck title waits on.
void DumpGuestThreads() {
  auto memory = kernel_memory();
  auto threads = kernel_state()->object_table()->GetObjectsByType<XThread>();
  XELOGI("Kinect: thread dump ({} threads)", threads.size());
  for (auto& thread : threads) {
    if (!thread->is_guest_thread() || !thread->thread_state()) {
      continue;
    }
    auto ctx = thread->thread_state()->context();
    const uint32_t lo = std::min(thread->stack_base(), thread->stack_limit());
    const uint32_t hi = std::max(thread->stack_base(), thread->stack_limit());
    std::string stack = fmt::format("{:08X}", uint32_t(ctx->lr));
    uint32_t sp = static_cast<uint32_t>(ctx->r[1]);
    for (int depth = 0; depth < 16; ++depth) {
      if (sp < lo || sp + 4 > hi) {
        break;
      }
      const uint32_t back =
          xe::load_and_swap<uint32_t>(memory->TranslateVirtual(sp));
      if (back <= sp || back < lo || back > hi) {
        break;
      }
      const uint32_t lr =
          xe::load_and_swap<uint32_t>(memory->TranslateVirtual(back - 8));
      stack += fmt::format(" {:08X}", lr);
      sp = back;
    }
    XELOGI("Kinect: thread {:08X} id {} '{}' r3 {:08X}: {}", thread->handle(),
           thread->thread_id(), thread->name(), uint32_t(ctx->r[3]), stack);
  }
}

// The fake camera's thread. It lives in the title process, like the camera
// driver's completions would appear to the title, and calls completion routines
// there: owed ones at once, frame reads filled about 30 times a second.
int FakeCameraMain() {
  using namespace std::chrono_literals;
  XThread* thread = XThread::GetCurrentThread();
  auto next_frame = std::chrono::steady_clock::now() + 33ms;
  uint32_t frame = 0;
  auto next_dump = std::chrono::steady_clock::now();
  while (true) {
    if (cvars::nui_dump_threads_seconds > 0 &&
        std::chrono::steady_clock::now() >= next_dump) {
      if (frame > 0) {
        DumpGuestThreads();
      }
      next_dump = std::chrono::steady_clock::now() +
                  std::chrono::seconds(cvars::nui_dump_threads_seconds);
    }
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
        std::vector<uint32_t> served;
        for (auto it = fake_camera_reads.begin();
             it != fake_camera_reads.end();) {
          if (std::find(served.begin(), served.end(), it->stream) !=
              served.end()) {
            ++it;
            continue;
          }
          served.push_back(it->stream);
          // Fill what the title asked for, never more than its buffer.
          uint32_t bytes = static_cast<uint32_t>(cvars::nui_fake_frame_bytes);
          if (it->size && (bytes == 0 || bytes > it->size)) {
            bytes = it->size;
          }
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
        SignalSkeletonReady();
        SignalImageStreamEvents();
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

// Writes one tracked NUI_SKELETON_DATA from 20 joints in skeleton space
// (meters; y up, z away from the sensor), Kinect joint order.
void FillSkeleton(uint8_t* skeleton, const float joints[][3]) {
  StoreBE32(skeleton, 0x00, 2);           // NUI_SKELETON_TRACKED.
  StoreBE32(skeleton, 0x04, 1);           // Tracking ID.
  StoreBE32(skeleton, 0x08, 0xFFFFFFFF);  // Enrollment index: none.
  StoreBE32(skeleton, 0x0C, 0xFF);        // User index: none.
  StoreVector(skeleton, 0x10, joints[0][0], joints[0][1], joints[0][2], 1.0f);
  for (uint32_t i = 0; i < kSkeletonJointCount; ++i) {
    StoreVector(skeleton, 0x20 + i * 16, joints[i][0], joints[i][1],
                joints[i][2], 1.0f);
    StoreBE32(skeleton, 0x160 + i * 4, 2);  // Joint tracked.
  }
}

// A player standing about 2.2 m from the sensor, one hand raised and waving.
void FillFakeSkeleton(uint8_t* skeleton, uint32_t frame_number) {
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
  const float wave = 0.12f * std::sin(frame_number * 0.25f);
  float joints[kSkeletonJointCount][3];
  for (uint32_t i = 0; i < kSkeletonJointCount; ++i) {
    joints[i][0] = kJoints[i][0] + ((i == 10 || i == 11) ? wave : 0.0f);
    joints[i][1] = kJoints[i][1];
    joints[i][2] = 2.2f + kJoints[i][2];
  }
  FillSkeleton(skeleton, joints);
}

// The latest skeleton from the webcam tool. Packet (little-endian): "KNCT",
// u32 version (1), u32 flags (bit 0: a player is tracked), 20 x 3 f32 joints
// in skeleton space.
struct NetworkSkeleton {
  std::mutex mutex;
  bool tracked = false;
  float joints[kSkeletonJointCount][3] = {};
  std::chrono::steady_clock::time_point received;
};
NetworkSkeleton network_skeleton;

void SkeletonReceiverMain(int port) {
#ifdef XE_PLATFORM_WIN32
  WSADATA wsa_data = {};
  WSAStartup(MAKEWORD(2, 2), &wsa_data);
  using socket_t = SOCKET;
  const socket_t invalid_socket = INVALID_SOCKET;
#else
  using socket_t = int;
  const socket_t invalid_socket = -1;
#endif
  socket_t sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (sock == invalid_socket) {
    XELOGE("Kinect: could not create the skeleton socket");
    return;
  }
  sockaddr_in address = {};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<uint16_t>(port));
  address.sin_addr.s_addr = htonl(0x7F000001);  // 127.0.0.1
  if (bind(sock, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
    XELOGE("Kinect: could not listen for skeletons on port {}", port);
    return;
  }
  XELOGI("Kinect: listening for skeletons on 127.0.0.1:{}", port);
  constexpr size_t kPacketSize = 12 + kSkeletonJointCount * 3 * 4;
  uint8_t packet[512];
  uint32_t packets = 0;
  while (true) {
    const int received =
        recv(sock, reinterpret_cast<char*>(packet), sizeof(packet), 0);
    if (received < static_cast<int>(kPacketSize) ||
        std::memcmp(packet, "KNCT", 4) != 0) {
      continue;
    }
    uint32_t flags;
    std::memcpy(&flags, packet + 8, 4);
    std::lock_guard<std::mutex> lock(network_skeleton.mutex);
    network_skeleton.tracked = (flags & 1) != 0;
    std::memcpy(network_skeleton.joints, packet + 12,
                sizeof(network_skeleton.joints));
    network_skeleton.received = std::chrono::steady_clock::now();
    if (++packets == 1) {
      XELOGI("Kinect: first skeleton received from the webcam tool");
    }
  }
}

// Copies the webcam tool's skeleton if it sent one in the last half second.
bool GetNetworkSkeleton(float joints[][3]) {
  std::lock_guard<std::mutex> lock(network_skeleton.mutex);
  if (!network_skeleton.tracked ||
      std::chrono::steady_clock::now() - network_skeleton.received >
          std::chrono::milliseconds(500)) {
    return false;
  }
  std::memcpy(joints, network_skeleton.joints, sizeof(network_skeleton.joints));
  return true;
}

// The skeleton last given to the title, for drawing depth frames.
struct DrawnSkeleton {
  std::mutex mutex;
  bool valid = false;
  float joints[kSkeletonJointCount][3] = {};
};
DrawnSkeleton drawn_skeleton;

// Draws the room and the player into a 16-bit NUI depth frame: each pixel is
// (millimeters << 3) | player index, big-endian, 320x240 at the NUI depth
// camera's focal length.
void DrawDepthImage(uint8_t* pixels, uint32_t width, uint32_t height,
                    uint32_t pitch_bytes) {
  const uint16_t background = static_cast<uint16_t>(
      std::clamp(cvars::nui_depth_background_mm, 400, 8000) << 3);
  std::vector<uint16_t> depth(size_t(width) * height, background);

  float joints[kSkeletonJointCount][3];
  bool valid;
  {
    std::lock_guard<std::mutex> lock(drawn_skeleton.mutex);
    valid = drawn_skeleton.valid;
    std::memcpy(joints, drawn_skeleton.joints, sizeof(joints));
  }
  if (valid) {
    // NuiTransformSkeletonToDepthImage at 320x240, scaled to this size.
    const float focal = 285.63f * (float(width) / 320.0f);
    auto project = [&](const float* p, float& u, float& v) {
      const float z = std::max(p[2], 0.3f);
      u = float(width) * 0.5f + p[0] * focal / z;
      v = float(height) * 0.5f - p[1] * focal / z;
    };
    struct Bone {
      int a, b;
      float radius;
    };
    static const Bone kBones[] = {
        {0, 1, 0.15f},  {1, 2, 0.16f},   {2, 3, 0.06f},   {3, 3, 0.11f},
        {2, 4, 0.07f},  {4, 5, 0.06f},   {5, 6, 0.05f},   {6, 7, 0.05f},
        {2, 8, 0.07f},  {8, 9, 0.06f},   {9, 10, 0.05f},  {10, 11, 0.05f},
        {0, 12, 0.09f}, {12, 13, 0.08f}, {13, 14, 0.06f}, {14, 15, 0.05f},
        {0, 16, 0.09f}, {16, 17, 0.08f}, {17, 18, 0.06f}, {18, 19, 0.05f},
        {4, 12, 0.10f}, {8, 16, 0.10f},
    };
    for (const Bone& bone : kBones) {
      float ua, va, ub, vb;
      project(joints[bone.a], ua, va);
      project(joints[bone.b], ub, vb);
      const float za = std::max(joints[bone.a][2], 0.3f);
      const float zb = std::max(joints[bone.b][2], 0.3f);
      const float ra = bone.radius * focal / za;
      const float rb = bone.radius * focal / zb;
      const float r = std::max(ra, rb);
      const int x0 = std::max(0, int(std::floor(std::min(ua, ub) - r)));
      const int x1 =
          std::min(int(width) - 1, int(std::ceil(std::max(ua, ub) + r)));
      const int y0 = std::max(0, int(std::floor(std::min(va, vb) - r)));
      const int y1 =
          std::min(int(height) - 1, int(std::ceil(std::max(va, vb) + r)));
      const float du = ub - ua, dv = vb - va;
      const float length2 = du * du + dv * dv;
      for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
          float t = 0.0f;
          if (length2 > 1e-6f) {
            t = std::clamp(((x - ua) * du + (y - va) * dv) / length2, 0.0f,
                           1.0f);
          }
          const float px = ua + du * t - x, py = va + dv * t - y;
          const float radius = ra + (rb - ra) * t;
          const float d2 = px * px + py * py;
          if (d2 > radius * radius) {
            continue;
          }
          // Round surface: nearer in the middle of the limb.
          const float z_center = za + (zb - za) * t;
          const float bulge =
              bone.radius *
              std::sqrt(std::max(0.0f, 1.0f - d2 / (radius * radius)));
          const int mm =
              std::clamp(int((z_center - bulge) * 1000.0f), 400, 8000);
          const uint16_t value = static_cast<uint16_t>((mm << 3) | 1);
          uint16_t& pixel = depth[size_t(y) * width + x];
          if ((pixel & 7) == 0 || value < pixel) {
            pixel = value;
          }
        }
      }
    }
  }
  for (uint32_t y = 0; y < height; ++y) {
    uint8_t* row = pixels + size_t(y) * pitch_bytes;
    for (uint32_t x = 0; x < width; ++x) {
      xe::store_and_swap<uint16_t>(row + x * 2, depth[size_t(y) * width + x]);
    }
  }
}

// Draws the player into the depth texture of a NUI image frame. The frame's
// texture is at +0x14; its fetch constant is at texture +0x1C.
void DrawDepthFrame(uint32_t frame_ptr) {
  auto memory = kernel_memory();
  const uint8_t* frame = memory->TranslateVirtual<const uint8_t*>(frame_ptr);
  const uint32_t texture_ptr = xe::load_and_swap<uint32_t>(frame + 0x14);
  if (!texture_ptr) {
    return;
  }
  const uint8_t* texture =
      memory->TranslateVirtual<const uint8_t*>(texture_ptr);
  const uint32_t dword0 = xe::load_and_swap<uint32_t>(texture + 0x1C);
  const uint32_t dword1 = xe::load_and_swap<uint32_t>(texture + 0x20);
  const uint32_t dword2 = xe::load_and_swap<uint32_t>(texture + 0x24);
  const uint32_t width = (dword2 & 0x1FFF) + 1;
  const uint32_t height = ((dword2 >> 13) & 0x1FFF) + 1;
  const uint32_t pitch = ((dword0 >> 22) & 0x1FF) * 32;
  const bool tiled = (dword0 >> 31) != 0;
  const uint32_t base = dword1 & 0xFFFFF000;
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1) < 4) {
    XELOGI(
        "Kinect: image frame {:08X} type {} resolution {} texture {:08X} "
        "{}x{} pitch {} format {} {} base {:08X}",
        frame_ptr, xe::load_and_swap<uint32_t>(frame + 0x0C),
        xe::load_and_swap<uint32_t>(frame + 0x10), texture_ptr, width, height,
        pitch, dword1 & 0x3F, tiled ? "tiled" : "linear", base);
  }
  // Only a linear 16-bit frame (texture format 24 is k_16, 10 is k_8_8).
  const uint32_t format = dword1 & 0x3F;
  if (tiled || !base || (format != 24 && format != 10) || width > 640 ||
      height > 480 || pitch < width) {
    return;
  }
  // Let the GPU's texture cache know the frame changes.
  if (base >= 0xA0000000) {
    memory->TriggerPhysicalMemoryCallbacks(
        xe::global_critical_region::AcquireDirect(), base, pitch * 2 * height,
        true, true);
  }
  uint8_t* pixels = memory->TranslatePhysical<uint8_t*>(base);
  // Log what the NUI code made of the camera data: center pixel, range and
  // pixels with a player index.
  static uint32_t frames_seen = 0;
  if (frames_seen < 5 || frames_seen % 300 == 0) {
    uint32_t min_mm = 0xFFFF, max_mm = 0, zero = 0, players = 0;
    for (uint32_t y = 0; y < height; ++y) {
      for (uint32_t x = 0; x < width; ++x) {
        const uint16_t v =
            xe::load_and_swap<uint16_t>(pixels + y * pitch * 2 + x * 2);
        const uint32_t mm = v >> 3;
        if (!mm) {
          ++zero;
        } else {
          min_mm = std::min(min_mm, mm);
          max_mm = std::max(max_mm, mm);
        }
        if (v & 7) {
          ++players;
        }
      }
    }
    const uint16_t center = xe::load_and_swap<uint16_t>(
        pixels + (height / 2) * pitch * 2 + (width / 2) * 2);
    XELOGI(
        "Kinect: NUI depth frame {}: center {:04X} ({} mm, player {}), "
        "{}-{} mm, {} empty, {} player pixels",
        frames_seen, center, center >> 3, center & 7, min_mm, max_mm, zero,
        players);
  }
  ++frames_seen;
  if (cvars::nui_depth_draw) {
    DrawDepthImage(pixels, width, height, pitch * 2);
  }
}

// Replaces Kinect Adventures' image frame helper 82A545B8(out, index): the
// same caching and NuiImageStreamGetNextFrame call, then the player is drawn
// into new depth frames (index 1).
void NuiImageFrameOverride(cpu::ppc::PPCContext* ppc_context, void*, void*) {
  constexpr uint32_t kHandleTable = 0x83AD31AC;
  constexpr uint32_t kFrameCache = 0x83AD31B8;
  constexpr uint32_t kNuiImageStreamGetNextFrame = 0x82D28FB8;
  auto memory = kernel_memory();
  const uint32_t out_ptr = static_cast<uint32_t>(ppc_context->r[3]);
  const uint32_t index = static_cast<uint32_t>(ppc_context->r[4]);
  const uint32_t handle = xe::load_and_swap<uint32_t>(
      memory->TranslateVirtual(kHandleTable + index * 4));
  if (handle == 0xFFFFFFFF) {
    ppc_context->r[3] = 0;
    return;
  }
  uint8_t* cache = memory->TranslateVirtual<uint8_t*>(kFrameCache + index * 4);
  const uint32_t cached = xe::load_and_swap<uint32_t>(cache);
  if (cached) {
    xe::store_and_swap<uint32_t>(memory->TranslateVirtual(out_ptr), cached);
    ppc_context->r[3] = 1;
    return;
  }
  uint64_t args[] = {handle, 0, out_ptr};
  const uint32_t result =
      static_cast<uint32_t>(kernel_state()->processor()->Execute(
          ppc_context->thread_state, kNuiImageStreamGetNextFrame, args, 3));
  const bool ok = int32_t(result) >= 0;
  if (ok) {
    const uint32_t frame_ptr =
        xe::load_and_swap<uint32_t>(memory->TranslateVirtual(out_ptr));
    xe::store_and_swap<uint32_t>(cache, frame_ptr);
    if (index == 1 && frame_ptr) {
      DrawDepthFrame(frame_ptr);
    }
  }
  ppc_context->r[3] = ok ? 1 : 0;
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
  const auto next_frame = last_frame + milliseconds(28);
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
  float joints[kSkeletonJointCount][3];
  const bool from_webcam = GetNetworkSkeleton(joints);
  if (from_webcam) {
    FillSkeleton(frame + kSkeletonDataOffset, joints);
  } else if (cvars::nui_fake_skeleton) {
    FillFakeSkeleton(frame + kSkeletonDataOffset, frame_number);
  }
  {
    // Keep the delivered skeleton for drawing depth frames.
    std::lock_guard<std::mutex> drawn_lock(drawn_skeleton.mutex);
    drawn_skeleton.valid = from_webcam || cvars::nui_fake_skeleton;
    if (drawn_skeleton.valid) {
      const uint8_t* data = frame + kSkeletonDataOffset;
      for (uint32_t i = 0; i < kSkeletonJointCount; ++i) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
          drawn_skeleton.joints[i][axis] =
              xe::load_and_swap<float>(data + 0x20 + i * 16 + axis * 4);
        }
      }
    }
  }
  // Log the source whenever it changes, and the hands every 2 seconds.
  static int last_source = -1;
  const int source = from_webcam ? 2 : (cvars::nui_fake_skeleton ? 1 : 0);
  static const char* const source_names[] = {"no player", "fake player",
                                             "webcam player"};
  if (source != last_source || frame_number <= 3) {
    XELOGI("Kinect: skeleton frame {} into {:08X}: {}", frame_number, frame_ptr,
           source_names[source]);
    last_source = source;
  }
  if (frame_number % 60 == 0 && source != 0) {
    const uint8_t* data = frame + kSkeletonDataOffset;
    auto joint = [data](int index, int axis) {
      return xe::load_and_swap<float>(data + 0x20 + index * 16 + axis * 4);
    };
    XELOGI(
        "Kinect: frame {} {}: head ({:.2f} {:.2f} {:.2f}) left hand ({:.2f} "
        "{:.2f} {:.2f}) right hand ({:.2f} {:.2f} {:.2f})",
        frame_number, source_names[source], joint(3, 0), joint(3, 1),
        joint(3, 2), joint(7, 0), joint(7, 1), joint(7, 2), joint(11, 0),
        joint(11, 1), joint(11, 2));
  }
  if (cvars::nui_depth_frame_function == "82A545B8" &&
      kernel_state()->title_id() == 0x4D5308ED) {
    // Kinect Adventures: watch (and optionally set) its skeleton mode and
    // first player slot.
    auto memory = kernel_memory();
    uint8_t* mode_ptr = memory->TranslateVirtual<uint8_t*>(0x83AB9FA8);
    if (cvars::nui_force_skeleton_mode >= 0) {
      xe::store_and_swap<uint32_t>(mode_ptr,
                                   uint32_t(cvars::nui_force_skeleton_mode));
    }
    const uint8_t* slots = memory->TranslateVirtual<const uint8_t*>(0x83AC0C80);
    const uint32_t mode = xe::load_and_swap<uint32_t>(mode_ptr);
    const uint32_t slot0 = xe::load_and_swap<uint32_t>(slots);
    const uint32_t slot0_id = xe::load_and_swap<uint32_t>(slots + 8);
    const uint32_t slot1 = xe::load_and_swap<uint32_t>(slots + 0x40);
    static uint32_t last[4] = {~0u, ~0u, ~0u, ~0u};
    if (mode != last[0] || slot0 != last[1] || slot0_id != last[2] ||
        slot1 != last[3]) {
      XELOGI("Kinect: frame {} mode {} slot0 state {} id {:08X} slot1 state {}",
             frame_number, mode, slot0, slot0_id, slot1);
      last[0] = mode;
      last[1] = slot0;
      last[2] = slot0_id;
      last[3] = slot1;
    }
  }
  ppc_context->r[3] = 0;  // S_OK.
}

// Runs at the start of the title's NuiSkeletonTrackingEnable(event, flags),
// which then runs as usual: keeps the event, which Xenia sets for every
// skeleton frame.
void NuiSkeletonTrackingEnableHook(cpu::ppc::PPCContext* ppc_context, void*,
                                   void*) {
  const uint32_t handle = static_cast<uint32_t>(ppc_context->r[3]);
  skeleton_ready_event.store(handle);
  XELOGI("Kinect: NuiSkeletonTrackingEnable(event {:08X}, flags {:08X})",
         handle, static_cast<uint32_t>(ppc_context->r[4]));
}

// Around the title's NuiImageStreamGetNextFrame(stream, timeout, frame_ptr):
// at entry the frame pointer's address is kept, at return a new depth frame
// gets the player drawn in.
thread_local uint32_t image_frame_out_ptr = 0;
std::atomic<uint32_t> image_frames_returned{0};
std::atomic<uint32_t> image_frames_missing{0};

void NuiImageStreamGetNextFrameEntry(cpu::ppc::PPCContext* ppc_context, void*,
                                     void*) {
  image_frame_out_ptr = static_cast<uint32_t>(ppc_context->r[5]);
}

void NuiImageStreamGetNextFrameReturn(cpu::ppc::PPCContext* ppc_context, void*,
                                      void*) {
  const uint32_t out_ptr = image_frame_out_ptr;
  image_frame_out_ptr = 0;
  const int32_t result = static_cast<int32_t>(ppc_context->r[3]);
  if (result < 0 || !out_ptr) {
    const uint32_t missing = ++image_frames_missing;
    if (missing <= 3 || missing % 1000 == 0) {
      XELOGI(
          "Kinect: NuiImageStreamGetNextFrame -> {:08X} ({} without a frame)",
          uint32_t(result), missing);
    }
    return;
  }
  const uint32_t frame_ptr =
      xe::load_and_swap<uint32_t>(kernel_memory()->TranslateVirtual(out_ptr));
  const uint32_t returned = ++image_frames_returned;
  if (returned <= 3 || returned % 1000 == 0) {
    XELOGI("Kinect: NuiImageStreamGetNextFrame frame {:08X} ({} returned)",
           frame_ptr, returned);
  }
  if (frame_ptr) {
    DrawDepthFrame(frame_ptr);
  }
}

// Depth frames made by Xenia, for titles whose NUI never finishes a camera
// frame. Streams are learned from NuiImageStreamOpen; depth streams (types 0
// and 7, depth with player index) get frames with the player drawn in.
struct SyntheticStream {
  uint32_t type = 0;
  uint32_t resolution = 0;
  uint32_t event = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t pitch = 0;  // Texels, a multiple of 32.
  uint32_t bytes_per_pixel = 2;
  bool color = false;
  uint32_t frames[2] = {};    // NUI_IMAGE_FRAME, 0x40 bytes each.
  uint32_t textures[2] = {};  // D3DTexture headers, 0x40 bytes each.
  uint32_t pixels[2] = {};    // Physical memory.
  uint32_t next = 0;
  uint32_t frame_number = 0;
  std::chrono::steady_clock::time_point last_frame;
};
std::mutex synthetic_streams_mutex;
std::map<uint32_t, SyntheticStream> synthetic_streams;
thread_local uint32_t stream_open_type = 0;
thread_local uint32_t stream_open_resolution = 0;
thread_local uint32_t stream_open_event = 0;
thread_local uint32_t stream_open_handle_ptr = 0;

void NuiImageStreamOpenEntry(cpu::ppc::PPCContext* ppc_context, void*, void*) {
  stream_open_type = static_cast<uint32_t>(ppc_context->r[3]);
  stream_open_resolution = static_cast<uint32_t>(ppc_context->r[4]);
  stream_open_event = static_cast<uint32_t>(ppc_context->r[7]);
  stream_open_handle_ptr = static_cast<uint32_t>(ppc_context->r[8]);
}

void NuiImageStreamOpenReturn(cpu::ppc::PPCContext* ppc_context, void*, void*) {
  const int32_t result = static_cast<int32_t>(ppc_context->r[3]);
  const uint32_t handle_ptr = stream_open_handle_ptr;
  stream_open_handle_ptr = 0;
  if (result < 0 || !handle_ptr) {
    XELOGI("Kinect: NuiImageStreamOpen(type {}, resolution {}) -> {:08X}",
           stream_open_type, stream_open_resolution, uint32_t(result));
    return;
  }
  auto memory = kernel_memory();
  const uint32_t handle =
      xe::load_and_swap<uint32_t>(memory->TranslateVirtual(handle_ptr));
  SyntheticStream stream;
  stream.type = stream_open_type;
  stream.resolution = stream_open_resolution;
  stream.event = stream_open_event;
  static const uint32_t kWidths[] = {80, 320, 640, 1280};
  static const uint32_t kHeights[] = {60, 240, 480, 960};
  const uint32_t r = std::min<uint32_t>(stream.resolution, 3);
  stream.width = kWidths[r];
  stream.height = kHeights[r];
  stream.pitch = (stream.width + 31) & ~31u;
  const bool depth = stream.type == 0 || stream.type == 7;
  // Type 1: the 640x480 color camera, X8R8G8B8 (NUI's own frames use D3DFMT
  // 0x28287EB2: k_8_8_8_8_AS_16_16_16_16, 8in32, gamma RGB, BGR1 swizzle).
  stream.color = stream.type == 1;
  stream.bytes_per_pixel = stream.color ? 4 : 2;
  if ((depth || stream.color) && cvars::nui_synthesize_depth_frames) {
    auto heap = memory->LookupHeapByType(true, 0x1000);
    for (int i = 0; i < 2; ++i) {
      stream.frames[i] = memory->SystemHeapAlloc(0x40);
      stream.textures[i] = memory->SystemHeapAlloc(0x40);
      uint32_t pixels = 0;
      const uint32_t pixel_bytes =
          stream.pitch * stream.height * stream.bytes_per_pixel;
      heap->Alloc(pixel_bytes, 0x1000,
                  kMemoryAllocationReserve | kMemoryAllocationCommit,
                  kMemoryProtectRead | kMemoryProtectWrite, false, &pixels);
      stream.pixels[i] = pixels;
      if (stream.color && pixels) {
        // A plain gray picture: B, G, R, X.
        std::memset(memory->TranslateVirtual(pixels),
                    cvars::nui_fake_color_byte & 0xFF, pixel_bytes);
      }
      std::memset(memory->TranslateVirtual(stream.frames[i]), 0, 0x40);
      uint8_t* texture = memory->TranslateVirtual(stream.textures[i]);
      std::memset(texture, 0, 0x40);
      // D3DResource: Common (type 3, texture), ReferenceCount; then the
      // texture fetch constant at +0x1C.
      xe::store_and_swap<uint32_t>(texture + 0x00, 3);
      xe::store_and_swap<uint32_t>(texture + 0x04, 1);
      gpu::xenos::xe_gpu_texture_fetch_t fetch = {};
      fetch.type = gpu::xenos::FetchConstantType::kTexture;
      fetch.pitch = stream.pitch >> 5;
      fetch.tiled = 0;
      fetch.base_address = pixels >> 12;
      fetch.size_2d.width = stream.width - 1;
      fetch.size_2d.height = stream.height - 1;
      if (stream.color) {
        fetch.format = gpu::xenos::TextureFormat::k_8_8_8_8_AS_16_16_16_16;
        fetch.endianness = gpu::xenos::Endian::k8in32;
        fetch.sign_x = gpu::xenos::TextureSign::kGamma;
        fetch.sign_y = gpu::xenos::TextureSign::kGamma;
        fetch.sign_z = gpu::xenos::TextureSign::kGamma;
        fetch.swizzle = 0xA0A;  // ZYX1.
        fetch.num_format = 0;
      } else {
        fetch.format = gpu::xenos::TextureFormat::k_16;
        fetch.endianness = gpu::xenos::Endian::k8in16;
        fetch.swizzle = 0x688;  // XYZW.
        // Integer: D3DFMT 0x1A220058, which NUI's hand pointer checks for.
        fetch.num_format = 1;
      }
      fetch.dimension = gpu::xenos::DataDimension::k2DOrStacked;
      const uint32_t dwords[6] = {fetch.dword_0, fetch.dword_1, fetch.dword_2,
                                  fetch.dword_3, fetch.dword_4, fetch.dword_5};
      for (int d = 0; d < 6; ++d) {
        xe::store_and_swap<uint32_t>(texture + 0x1C + d * 4, dwords[d]);
      }
    }
  }
  XELOGI(
      "Kinect: NuiImageStreamOpen(type {}, resolution {}, event {:08X}) -> "
      "stream {:08X}{}",
      stream.type, stream.resolution, stream.event, handle,
      stream.frames[0] ? (stream.color ? ", Xenia makes its color frames"
                                       : ", Xenia makes its depth frames")
                       : "");
  std::lock_guard<std::mutex> lock(synthetic_streams_mutex);
  synthetic_streams[handle] = stream;
}

// Replaces NuiImageStreamGetNextFrame(stream, timeout, frame_ptr) when depth
// frames are made by Xenia: depth streams get a new frame about 30 times a
// second, other streams never have one.
void NuiImageStreamGetNextFrameOverride(cpu::ppc::PPCContext* ppc_context,
                                        void*, void*) {
  using namespace std::chrono;
  const uint32_t handle = static_cast<uint32_t>(ppc_context->r[3]);
  const uint32_t timeout_ms = static_cast<uint32_t>(ppc_context->r[4]);
  const uint32_t out_ptr = static_cast<uint32_t>(ppc_context->r[5]);
  auto memory = kernel_memory();
  if (out_ptr) {
    xe::store_and_swap<uint32_t>(memory->TranslateVirtual(out_ptr), 0);
  }
  std::unique_lock<std::mutex> lock(synthetic_streams_mutex);
  auto it = synthetic_streams.find(handle);
  if (it == synthetic_streams.end() || !it->second.frames[0] || !out_ptr) {
    lock.unlock();
    if (timeout_ms) {
      std::this_thread::sleep_for(
          milliseconds(std::min<uint32_t>(timeout_ms, 33)));
    }
    ppc_context->r[3] = 0x8000000A;  // E_PENDING: no frame.
    return;
  }
  SyntheticStream& stream = it->second;
  auto now = steady_clock::now();
  const auto due = stream.last_frame + milliseconds(30);
  if (now < due) {
    if (timeout_ms != 0xFFFFFFFF && now + milliseconds(timeout_ms) < due) {
      ppc_context->r[3] = 0x8000000A;
      return;
    }
    lock.unlock();
    std::this_thread::sleep_until(due);
    lock.lock();
    now = steady_clock::now();
  }
  stream.last_frame = now;
  const uint32_t index = stream.next;
  stream.next ^= 1;
  ++stream.frame_number;
  const uint32_t frame_ptr = stream.frames[index];
  uint8_t* frame = memory->TranslateVirtual<uint8_t*>(frame_ptr);
  std::memset(frame, 0, 0x40);
  xe::store_and_swap<uint64_t>(frame + 0x00,
                               uint64_t(stream.frame_number) * 333333);
  xe::store_and_swap<uint32_t>(frame + 0x08, stream.frame_number);
  xe::store_and_swap<uint32_t>(frame + 0x0C, stream.type);
  xe::store_and_swap<uint32_t>(frame + 0x10, stream.resolution);
  xe::store_and_swap<uint32_t>(frame + 0x14, stream.textures[index]);
  const uint32_t pixels = stream.pixels[index];
  const uint32_t width = stream.width, height = stream.height,
                 pitch = stream.pitch;
  const uint32_t frame_number = stream.frame_number;
  const bool color = stream.color;
  lock.unlock();
  if (!color) {
    memory->TriggerPhysicalMemoryCallbacks(
        xe::global_critical_region::AcquireDirect(), pixels, pitch * 2 * height,
        true, true);
    DrawDepthImage(memory->TranslateVirtual<uint8_t*>(pixels), width, height,
                   pitch * 2);
  }
  if (frame_number <= 2) {
    XELOGI("Kinect: made {} frame {} ({}x{}) for stream {:08X}",
           color ? "color" : "depth", frame_number, width, height, handle);
  }
  xe::store_and_swap<uint32_t>(memory->TranslateVirtual(out_ptr), frame_ptr);
  ppc_context->r[3] = 0;  // S_OK.
}

// Replaces NuiImageStreamReleaseFrame when Xenia makes the frames.
void NuiImageStreamReleaseFrameOverride(cpu::ppc::PPCContext* ppc_context,
                                        void*, void*) {
  ppc_context->r[3] = 0;
}

void SignalImageStreamEvents() {
  std::vector<uint32_t> events;
  {
    std::lock_guard<std::mutex> lock(synthetic_streams_mutex);
    for (auto& entry : synthetic_streams) {
      if (entry.second.frames[0] && entry.second.event) {
        events.push_back(entry.second.event);
      }
    }
  }
  for (uint32_t handle : events) {
    auto event = kernel_state()->object_table()->LookupObject<XEvent>(handle);
    if (event) {
      event->Set(0, false);
    }
  }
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
    // A wrong address (settings meant for another game) would patch the
    // middle of some unrelated code: only hook what starts like a function.
    auto starts_function = [](uint32_t guest_address) {
      const uint32_t first = xe::load_and_swap<uint32_t>(
          kernel_memory()->TranslateVirtual(guest_address));
      return first == 0x7D8802A6;  // mflr r12
    };
    if (!starts_function(address)) {
      XELOGE(
          "Kinect: {:08X} is not the start of a function in this game; "
          "nui_skeleton_function is probably meant for another game",
          address);
      return;
    }
    processor->OverrideGuestFunction(
        address, processor->DefineBuiltin("NuiSkeletonGetNextFrame",
                                          NuiSkeletonGetNextFrameOverride,
                                          nullptr, nullptr));
    XELOGI("Kinect: answering NuiSkeletonGetNextFrame at {:08X}", address);
    if (!cvars::nui_tracking_enable_function.empty()) {
      const uint32_t enable_address = static_cast<uint32_t>(std::strtoul(
          cvars::nui_tracking_enable_function.c_str(), nullptr, 16));
      if (enable_address && starts_function(enable_address)) {
        processor->SetGuestFunctionEntryHook(
            enable_address,
            processor->DefineBuiltin("NuiSkeletonTrackingEnableHook",
                                     NuiSkeletonTrackingEnableHook, nullptr,
                                     nullptr));
        XELOGI("Kinect: watching NuiSkeletonTrackingEnable at {:08X}",
               enable_address);
      } else {
        XELOGE(
            "Kinect: {:08X} is not a function start; "
            "nui_tracking_enable_function ignored",
            enable_address);
      }
    }
    auto parse_address = [](const std::string& text) {
      return static_cast<uint32_t>(std::strtoul(text.c_str(), nullptr, 16));
    };
    if (!cvars::nui_image_stream_open_function.empty()) {
      const uint32_t open_address =
          parse_address(cvars::nui_image_stream_open_function);
      if (open_address && starts_function(open_address)) {
        processor->SetGuestFunctionEntryHook(
            open_address, processor->DefineBuiltin("NuiImageStreamOpenEntry",
                                                   NuiImageStreamOpenEntry,
                                                   nullptr, nullptr));
        processor->SetGuestFunctionReturnHook(
            open_address, processor->DefineBuiltin("NuiImageStreamOpenReturn",
                                                   NuiImageStreamOpenReturn,
                                                   nullptr, nullptr));
        XELOGI("Kinect: watching NuiImageStreamOpen at {:08X}", open_address);
      }
    }
    const uint32_t image_address =
        cvars::nui_image_frame_function.empty()
            ? 0
            : parse_address(cvars::nui_image_frame_function);
    if (image_address && !starts_function(image_address)) {
      XELOGE(
          "Kinect: {:08X} is not a function start; "
          "nui_image_frame_function ignored",
          image_address);
    } else if (image_address && cvars::nui_synthesize_depth_frames) {
      processor->OverrideGuestFunction(
          image_address,
          processor->DefineBuiltin("NuiImageStreamGetNextFrame",
                                   NuiImageStreamGetNextFrameOverride, nullptr,
                                   nullptr));
      const uint32_t release_address =
          parse_address(cvars::nui_image_release_function);
      if (release_address && starts_function(release_address)) {
        processor->OverrideGuestFunction(
            release_address,
            processor->DefineBuiltin("NuiImageStreamReleaseFrame",
                                     NuiImageStreamReleaseFrameOverride,
                                     nullptr, nullptr));
      }
      XELOGI(
          "Kinect: making depth frames for NuiImageStreamGetNextFrame at "
          "{:08X} (release {:08X})",
          image_address, release_address);
    } else if (image_address) {
      processor->SetGuestFunctionEntryHook(
          image_address,
          processor->DefineBuiltin("NuiImageStreamGetNextFrameEntry",
                                   NuiImageStreamGetNextFrameEntry, nullptr,
                                   nullptr));
      processor->SetGuestFunctionReturnHook(
          image_address,
          processor->DefineBuiltin("NuiImageStreamGetNextFrameReturn",
                                   NuiImageStreamGetNextFrameReturn, nullptr,
                                   nullptr));
      XELOGI("Kinect: drawing the player into depth frames from {:08X}",
             image_address);
    }
    if (cvars::nui_depth_frame_function == "82A545B8" &&
        kernel_state()->title_id() == 0x4D5308ED) {
      processor->OverrideGuestFunction(
          0x82A545B8,
          processor->DefineBuiltin("NuiImageFrame", NuiImageFrameOverride,
                                   nullptr, nullptr));
      XELOGI("Kinect: drawing the player into depth frames (82A545B8)");
    }
    if (cvars::nui_skeleton_udp_port > 0) {
      std::thread(SkeletonReceiverMain, cvars::nui_skeleton_udp_port).detach();
    }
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
        fake_camera_reads.push_back({request_ptr.value(), completion_routine,
                                     request[6], request[7], request[8]});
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
