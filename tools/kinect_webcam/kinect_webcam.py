"""Kinect webcam tool for the Xenia Kinect research build.

Tracks your body with a webcam (Google MediaPipe Pose), turns the pose into a
Kinect skeleton (20 joints, meters, Kinect skeleton space) and sends it to
Xenia over UDP on 127.0.0.1. Xenia uses it in place of the Kinect's own
skeleton when [Kinect] nui_skeleton_udp_port matches --port.

Packet (little-endian): b"KNCT", u32 version (1), u32 flags (bit 0: tracked),
then 20 x (x, y, z) float32.

Keys in the preview window: Q or Esc quits, M flips left/right, C tries the next camera,
K makes where you stand now the starting spot.
"""

import argparse
import math
import socket
import struct
import time

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Pose landmark indices.
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_PINKY, RIGHT_PINKY = 17, 18
LEFT_INDEX, RIGHT_INDEX = 19, 20
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_FOOT, RIGHT_FOOT = 31, 32

KINECT_JOINT_NAMES = [
    "HipCenter", "Spine", "ShoulderCenter", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
]


def mid(a, b):
    return (a + b) * 0.5


def to_kinect_joints(world, reach_gain=1.0, foreshorten=True):
    """MediaPipe world landmarks (meters, origin between the hips, y down,
    x to the image's right) to 20 Kinect joints relative to the hip center
    (y up, x to the sensor's left, z away from the sensor)."""
    p = np.array([[-l.x, -l.y, l.z] for l in world.landmark], dtype=np.float32)
    hip_center = mid(p[LEFT_HIP], p[RIGHT_HIP])
    shoulder_center = mid(p[LEFT_SHOULDER], p[RIGHT_SHOULDER])
    head = mid(p[LEFT_EAR], p[RIGHT_EAR])
    head[1] += 0.05
    joints = [
        hip_center,
        hip_center + (shoulder_center - hip_center) * 0.3,
        shoulder_center,
        head,
        p[LEFT_SHOULDER], p[LEFT_ELBOW], p[LEFT_WRIST],
        mid(p[LEFT_PINKY], p[LEFT_INDEX]),
        p[RIGHT_SHOULDER], p[RIGHT_ELBOW], p[RIGHT_WRIST],
        mid(p[RIGHT_PINKY], p[RIGHT_INDEX]),
        p[LEFT_HIP], p[LEFT_KNEE], p[LEFT_ANKLE], p[LEFT_FOOT],
        p[RIGHT_HIP], p[RIGHT_KNEE], p[RIGHT_ANKLE], p[RIGHT_FOOT],
    ]
    joints = np.array(joints, dtype=np.float32) - hip_center
    if foreshorten:
        foreshorten_arms(joints)
    # A webcam judges how far a hand reaches toward the screen poorly: make
    # forward/back arm movement bigger (dart throws, bowling, punches).
    if reach_gain != 1.0:
        for shoulder, arm in ((4, (5, 6, 7)), (8, (9, 10, 11))):
            base = joints[shoulder, 2]
            for i in arm:
                joints[i, 2] = base + (joints[i, 2] - base) * reach_gain
    return joints


def foreshorten_arms(joints):
    """Work out how far each arm reaches toward the screen from how short it
    looks: a bone pointing at the camera looks short, one held sideways looks
    full length. A webcam's own depth guess barely changes between an arm held
    out at the screen and a hand pulled back to the shoulder; this does.
    Joints are Kinect-style: z grows away from the sensor."""
    shoulder_width = float(np.linalg.norm(joints[4, :2] - joints[8, :2]))
    for shoulder, elbow, wrist, hand in ((4, 5, 6, 7), (8, 9, 10, 11)):
        s, e, w, h = (joints[i].copy() for i in (shoulder, elbow, wrist, hand))
        new_z = []
        base_z = s[2]
        # Upper arm: forward unless the webcam clearly saw the elbow behind
        # the shoulder. Forearm: follow the webcam's side (a hand pulled
        # back toward the face is behind its elbow).
        for a, b, ratio, behind in ((s, e, 0.75, 0.08), (e, w, 0.62, 0.02)):
            length = max(float(np.linalg.norm(b - a)), ratio * shoulder_width)
            seen = float(np.linalg.norm(b[:2] - a[:2]))
            depth = math.sqrt(max(length * length - seen * seen, 0.0))
            sign = 1.0 if (b[2] - a[2]) > behind else -1.0
            base_z = base_z + sign * depth
            new_z.append(base_z)
        joints[elbow, 2] = new_z[0]
        joints[wrist, 2] = new_z[1]
        joints[hand, 2] = new_z[1] + float(np.clip(h[2] - w[2], -0.08, 0.08))


def estimate_distance(image_landmarks, world, frame_width, fov_degrees):
    """Distance to the player from shoulder width: real width (world, m)
    against width in the image (pixels)."""
    focal = (frame_width * 0.5) / math.tan(math.radians(fov_degrees) * 0.5)
    ls, rs = image_landmarks.landmark[LEFT_SHOULDER], image_landmarks.landmark[RIGHT_SHOULDER]
    width_px = math.hypot((ls.x - rs.x) * frame_width, 0.0)
    wl, wr = world.landmark[LEFT_SHOULDER], world.landmark[RIGHT_SHOULDER]
    width_m = math.dist((wl.x, wl.y, wl.z), (wr.x, wr.y, wr.z))
    if width_px < 5 or width_m < 0.05:
        return None
    return focal * width_m / width_px


class OneEuroFilter:
    """Smooths joints a lot when they hold still (a steady cursor) and little
    when they move fast (no lag on swings): the 1-euro filter."""

    def __init__(self, min_cutoff=1.2, beta=1.5, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = None

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = self.dx + (dx - self.dx) * a_d
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
        self.x = self.x + (x - self.x) * a
        return self.x.copy()


def open_camera(index):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--port", type=int, default=7790, help="Xenia's UDP port (default 7790)")
    parser.add_argument("--fov", type=float, default=60.0,
                        help="webcam horizontal field of view in degrees (default 60)")
    parser.add_argument("--hip-height", type=float, default=0.0,
                        help="hip height relative to the virtual sensor, meters (default 0)")
    parser.add_argument("--distance", type=float, default=2.2,
                        help="distance the game sees you at where you stood when the tool started "
                             "(or when you pressed K), meters (default 2.2)")
    parser.add_argument("--side-gain", type=float, default=2.5,
                        help="how much bigger sideways steps look to the game (default 2.5; "
                             "[ and ] change it while running)")
    parser.add_argument("--recenter", type=float, default=15.0,
                        help="seconds over which your starting spot drifts to where "
                             "you stand (0 = never; default 15)")
    parser.add_argument("--snapshot-seconds", type=float, default=3.0,
                        help="save a picture of the preview with the numbers sent every N "
                             "seconds (0 = off; default 3)")
    parser.add_argument("--snapshot-path", default="webcam_snapshot.jpg",
                        help="where the snapshot goes (default webcam_snapshot.jpg)")
    parser.add_argument("--countdown", type=float, default=5.0,
                        help="seconds to walk to your spot before it is set (default 5)")
    parser.add_argument("--min-visibility", type=float, default=0.65,
                        help="How clearly a body must be seen to count as a "
                             "player, 0 to 1 (default 0.65); raise it if "
                             "furniture gets tracked")
    parser.add_argument("--reach-gain", type=float, default=1.3,
                        help="How much bigger to make arm movement toward and "
                             "away from the screen (default 1.3)")
    parser.add_argument("--webcam-depth", action="store_true",
                        help="Use the webcam's own guess of how far arms "
                             "reach forward instead of working it out from "
                             "how short they look")
    parser.add_argument("--smooth", type=float, default=1.2,
                        help="How steady the joints are when you hold still: "
                             "lower is steadier, higher follows faster "
                             "(default 1.2)")
    parser.add_argument("--hold", type=float, default=0.7,
                        help="seconds to keep the last pose when tracking drops (default 0.7)")
    parser.add_argument("--mirror", action="store_true", help="flip left and right")
    parser.add_argument("--no-preview", action="store_true", help="don't show the preview window")
    parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.self_test:
        # Loads the pose model on a blank frame so a broken build fails in CI.
        with mp.solutions.pose.Pose(model_complexity=1) as test_pose:
            test_pose.process(np.zeros((480, 640, 3), dtype=np.uint8))
        print("self-test ok")
        return 0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = ("127.0.0.1", args.port)

    camera = args.camera
    capture = open_camera(camera)
    if capture is None:
        print(f"Could not open webcam {camera}. Try --camera 1.")
        return 1

    pose = mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=True,
                                  min_detection_confidence=0.6,
                                  min_tracking_confidence=0.7)
    drawing = mp.solutions.drawing_utils
    mirror = args.mirror
    distance = 2.2
    sent = 0
    last_joints = None
    joint_filter = OneEuroFilter(min_cutoff=args.smooth)
    last_tracked_time = 0.0
    calibration = None
    last_snapshot = 0.0
    previous_calibration = None
    spot_time = time.time() + args.countdown
    side_gain = args.side_gain
    last_time = time.time()
    fps = 0.0
    print(f"Sending Kinect skeletons to 127.0.0.1:{args.port}. Q or Esc quits, M flips left/right.")

    while True:
        ok, frame = capture.read()
        if not ok:
            time.sleep(0.01)
            continue
        height, width = frame.shape[:2]
        result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        tracked = False
        joints = np.zeros((20, 3), dtype=np.float32)
        if result.pose_world_landmarks and result.pose_landmarks:
            lm = result.pose_landmarks.landmark
            # Clutter (boxes, chairs) can look like a faint person: only count
            # a body whose shoulders and face are clearly visible.
            visible = min(lm[LEFT_SHOULDER].visibility, lm[RIGHT_SHOULDER].visibility,
                          lm[NOSE].visibility + 0.1)
            if visible > args.min_visibility:
                tracked = True
                joints = to_kinect_joints(result.pose_world_landmarks,
                                          args.reach_gain,
                                          not args.webcam_depth)
                if mirror:
                    joints[:, 0] *= -1.0
                    joints = joints[[0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
                                     16, 17, 18, 19, 12, 13, 14, 15]]
                # Where you are in the room, from the picture: body size gives
                # the distance, the body's position gives left/right and up/down.
                # The first frames (or K) record where you stand as the base.
                focal = (width * 0.5) / math.tan(math.radians(args.fov) * 0.5)
                ls, rs = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]
                lh, rh = lm[LEFT_HIP], lm[RIGHT_HIP]
                shoulder_px = np.array([(ls.x + rs.x) * 0.5 * width, (ls.y + rs.y) * 0.5 * height])
                hip_px = np.array([(lh.x + rh.x) * 0.5 * width, (lh.y + rh.y) * 0.5 * height])
                hips_visible = min(lh.visibility, rh.visibility) > 0.5
                shoulder_width = math.hypot((ls.x - rs.x) * width, (ls.y - rs.y) * height)
                torso = float(np.linalg.norm(hip_px - shoulder_px))
                anchor = hip_px if hips_visible else shoulder_px
                if calibration is None and time.time() < spot_time:
                    # Countdown: keep the last spot (or the frame center) until it ends.
                    pass
                elif calibration is None or calibration["frames"] < 15:
                    if calibration is None:
                        calibration = {"frames": 0, "torso": 0.0, "width": 0.0, "x": 0.0,
                                       "hip_y": 0.0, "shoulder_y": 0.0, "hips": hips_visible}
                    c = calibration
                    c["frames"] += 1
                    k = 1.0 / c["frames"]
                    c["torso"] += (torso - c["torso"]) * k
                    c["width"] += (shoulder_width - c["width"]) * k
                    c["hip_y"] += (hip_px[1] - c["hip_y"]) * k
                    c["x"] += (anchor[0] - c["x"]) * k
                    c["shoulder_y"] += (shoulder_px[1] - c["shoulder_y"]) * k
                    c["hips"] = c["hips"] and hips_visible
                c = calibration or previous_calibration or {
                    "frames": 0, "torso": torso, "width": shoulder_width, "x": width * 0.5,
                    "hip_y": hip_px[1], "shoulder_y": shoulder_px[1], "hips": hips_visible}
                if calibration is not None and calibration["frames"] >= 15 and \
                        args.recenter > 0:
                    # Drift the starting spot toward where you are, so a spot set
                    # in the wrong place fixes itself; quick moves still count.
                    k = 1.0 / max(1.0, args.recenter * max(fps, 10.0))
                    c["x"] += (anchor[0] - c["x"]) * k
                    c["hip_y"] += (hip_px[1] - c["hip_y"]) * k
                    c["shoulder_y"] += (shoulder_px[1] - c["shoulder_y"]) * k
                    c["torso"] += (torso - c["torso"]) * k
                    c["width"] += (shoulder_width - c["width"]) * k
                if hips_visible and c["hips"] and c["torso"] > 5:
                    scale = c["torso"] / max(torso, 1.0)
                    ref_y = c["hip_y"]
                else:
                    scale = c["width"] / max(shoulder_width, 1.0)
                    ref_y = c["shoulder_y"] if not hips_visible else c["hip_y"]
                target_distance = min(max(args.distance * scale, 0.8), 4.5)
                distance += (target_distance - distance) * 0.35
                # Sideways from the starting spot, made bigger so small rooms work.
                offset_x = -(anchor[0] - c["x"]) / focal * distance * side_gain
                if mirror:
                    offset_x = -offset_x
                offset_y = (ref_y - anchor[1]) / focal * distance
                joints[:, 0] += offset_x
                joints[:, 1] += args.hip_height + offset_y
                joints[:, 2] += distance
                # Smoothing against webcam jitter: steady when still, quick
                # when moving.
                joints = joint_filter(joints, time.time()).astype(np.float32)
                last_joints = joints
                last_tracked_time = time.time()

        # Short dropouts keep the last pose so the game doesn't lose the player.
        if not tracked and last_joints is not None and \
                time.time() - last_tracked_time < args.hold:
            tracked = True
            joints = last_joints
        if not tracked:
            last_joints = None
            joint_filter.reset()

        packet = b"KNCT" + struct.pack("<II", 1, 1 if tracked else 0) + joints.astype("<f4").tobytes()
        sock.sendto(packet, target)
        sent += 1

        now = time.time()
        fps = fps * 0.9 + (1.0 / max(now - last_time, 1e-3)) * 0.1
        last_time = now

        if not args.no_preview:
            preview = frame.copy()
            if result.pose_landmarks:
                drawing.draw_landmarks(preview, result.pose_landmarks,
                                       mp.solutions.pose.POSE_CONNECTIONS)
            # Flip before drawing text so the text reads normally.
            preview = cv2.flip(preview, 1)
            status = "TRACKED" if tracked else "no player"
            color = (0, 200, 0) if tracked else (0, 0, 255)
            if calibration is None and time.time() < spot_time:
                status = f"GO TO YOUR SPOT {spot_time - time.time():.0f}"
                color = (0, 200, 255)
            elif tracked and (calibration is None or calibration["frames"] < 15):
                status = "SETTING SPOT"
            cv2.putText(preview, f"{status}  camera {camera}  {distance:.1f} m  side x{side_gain:.1f}  {fps:.0f} fps"
                        f"{'  mirrored' if mirror else ''}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(preview, "Q quit  M flip  C camera  K set spot  [ ] sideways", (10, height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if args.snapshot_seconds > 0 and now - last_snapshot >= args.snapshot_seconds:
                # A picture of what the tool sees and sends, for troubleshooting.
                last_snapshot = now
                snap = preview.copy()
                if tracked and joints is not None:
                    names = {3: "head", 0: "hips", 7: "left hand", 11: "right hand"}
                    for row, (index, name) in enumerate(names.items()):
                        x, y, z = joints[index]
                        cv2.putText(snap, f"{name}: x {x:+.2f}  y {y:+.2f}  z {z:.2f}",
                                    (10, 60 + row * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (255, 255, 0), 2)
                try:
                    cv2.imwrite(args.snapshot_path, snap)
                except Exception:
                    pass
            cv2.imshow("Kinect webcam -> Xenia", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
            if key in (ord("["), ord("]")):
                side_gain = max(0.5, min(6.0, side_gain + (0.5 if key == ord("]") else -0.5)))
                print(f"Sideways gain {side_gain:.1f}")
            if key == ord("k"):
                previous_calibration = calibration
                calibration = None
                spot_time = time.time() + args.countdown
                print(f"Walk to the middle of your play area: setting your spot in "
                      f"{args.countdown:.0f} seconds.")
            if key == ord("c"):
                # Try the next camera numbers until one opens.
                for step in range(1, 6):
                    candidate = (camera + step) % 6
                    new_capture = open_camera(candidate)
                    if new_capture is not None:
                        capture.release()
                        capture, camera = new_capture, candidate
                        print(f"Switched to camera {camera}")
                        break

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
