import argparse
import json
import time
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Upper-body landmarks from MediaPipe Pose (33 landmarks total)
UPPER_BODY_LANDMARK_IDS = [
    0,  # nose
    1, 2, 3,  # left eye inner, eye, eye outer
    4, 5, 6,  # right eye inner, eye, eye outer
    7, 8,  # ears
    9, 10,  # mouth corners
    11, 12,  # shoulders
    13, 14,  # elbows
    15, 16,  # wrists
    17, 18,  # pinkies
    19, 20,  # index fingers
    21, 22,  # thumbs
    23, 24,  # hips (for a stable upper-body frame)
]

# Connections for upper-body skeleton drawing
UPPER_BODY_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (3, 7), (6, 8),
    (9, 10),
]

# Fallback names if PoseLandmark enum is unavailable.
POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


def get_pose_api():
    """Get MediaPipe Pose API with compatibility for multiple package layouts."""
    pose_module = None

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        pose_module = mp.solutions.pose
    else:
        try:
            from mediapipe.python.solutions import pose as mp_pose  # type: ignore

            pose_module = mp_pose
        except Exception as exc:
            raise RuntimeError(
                "Cannot find MediaPipe Pose API. Please install an official version, e.g. "
                "pip install mediapipe==0.10.14"
            ) from exc

    if not hasattr(pose_module, "Pose"):
        raise RuntimeError(
            "MediaPipe Pose API is not available in your installation. "
            "Try: pip install --upgrade mediapipe==0.10.14"
        )

    pose_landmark_enum = getattr(pose_module, "PoseLandmark", None)
    return pose_module, pose_landmark_enum


def get_landmark_name(idx: int, pose_landmark_enum) -> str:
    if pose_landmark_enum is not None:
        try:
            return pose_landmark_enum(idx).name.lower()
        except Exception:
            pass

    if 0 <= idx < len(POSE_LANDMARK_NAMES):
        return POSE_LANDMARK_NAMES[idx]
    return f"landmark_{idx}"


class WebcamSource:
    def __init__(self, camera_id: int, width: int, height: int):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam camera index: {camera_id}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        ok, color = self.cap.read()
        if not ok:
            return False, None, None
        return True, color, None

    def close(self) -> None:
        self.cap.release()


class RealSenseSource:
    def __init__(self, width: int, height: int, fps: int):
        try:
            import pyrealsense2 as rs  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "pyrealsense2 is required for D435i. Install it first, for example: "
                "pip install pyrealsense2"
            ) from exc

        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return False, None, None

        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * self.depth_scale

        return True, color, depth_m

    def close(self) -> None:
        self.pipeline.stop()


def depth_at_pixel(depth_m: Optional[np.ndarray], x: int, y: int, radius: int = 2) -> Optional[float]:
    if depth_m is None:
        return None

    height, width = depth_m.shape
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)

    patch = depth_m[y0:y1, x0:x1]
    valid = patch[(patch > 0.1) & (patch < 10.0)]
    if valid.size == 0:
        return None

    return float(np.median(valid))


def draw_upper_body(
    image: np.ndarray,
    landmarks,
    visibility_thr: float,
    line_color: Tuple[int, int, int] = (40, 220, 60),
    point_color: Tuple[int, int, int] = (255, 220, 0),
) -> None:
    height, width, _ = image.shape

    for start, end in UPPER_BODY_CONNECTIONS:
        l_start = landmarks[start]
        l_end = landmarks[end]
        if l_start.visibility < visibility_thr or l_end.visibility < visibility_thr:
            continue
        x1, y1 = int(l_start.x * width), int(l_start.y * height)
        x2, y2 = int(l_end.x * width), int(l_end.y * height)
        cv2.line(image, (x1, y1), (x2, y2), line_color, 2, cv2.LINE_AA)

    for idx in UPPER_BODY_LANDMARK_IDS:
        point = landmarks[idx]
        if point.visibility < visibility_thr:
            continue
        x, y = int(point.x * width), int(point.y * height)
        cv2.circle(image, (x, y), 4, point_color, -1, cv2.LINE_AA)


def extract_upper_body_data(
    landmarks,
    pose_landmark_enum,
    frame_width: int,
    frame_height: int,
    visibility_thr: float,
    depth_m: Optional[np.ndarray],
    depth_radius: int,
) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}

    for idx in UPPER_BODY_LANDMARK_IDS:
        landmark = landmarks[idx]
        if landmark.visibility < visibility_thr:
            continue

        name = get_landmark_name(idx, pose_landmark_enum)
        px = int(landmark.x * frame_width)
        py = int(landmark.y * frame_height)

        record: Dict[str, float] = {
            "x": float(landmark.x),
            "y": float(landmark.y),
            "z": float(landmark.z),
            "visibility": float(landmark.visibility),
            "pixel_x": float(px),
            "pixel_y": float(py),
        }

        depth_value = depth_at_pixel(depth_m, px, py, radius=depth_radius)
        if depth_value is not None:
            record["depth_m"] = depth_value

        result[name] = record

    return result


def build_source(source: str, camera_id: int, width: int, height: int, fps: int):
    if source == "webcam":
        return WebcamSource(camera_id=camera_id, width=width, height=height)
    return RealSenseSource(width=width, height=height, fps=fps)


def run_pose(
    source: str,
    camera_id: int,
    width: int,
    height: int,
    fps: int,
    min_detection_confidence: float,
    min_tracking_confidence: float,
    visibility_thr: float,
    depth_radius: int,
    save_json: str,
) -> None:
    pose_module, pose_landmark_enum = get_pose_api()
    frame_source = build_source(source=source, camera_id=camera_id, width=width, height=height, fps=fps)

    try:
        # model_complexity=2 favors precision over speed
        with pose_module.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        ) as pose:
            frame_id = 0

            while True:
                ok, color_frame, depth_frame_m = frame_source.read()
                if not ok or color_frame is None:
                    print("Failed to read frame from camera. Exiting.")
                    break

                frame_id += 1
                frame_height, frame_width, _ = color_frame.shape

                frame_rgb = cv2.cvtColor(color_frame, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                output = pose.process(frame_rgb)

                if output.pose_landmarks:
                    landmarks = output.pose_landmarks.landmark
                    draw_upper_body(color_frame, landmarks, visibility_thr)

                    upper_body_data = extract_upper_body_data(
                        landmarks=landmarks,
                        pose_landmark_enum=pose_landmark_enum,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        visibility_thr=visibility_thr,
                        depth_m=depth_frame_m,
                        depth_radius=depth_radius,
                    )

                    cv2.putText(
                        color_frame,
                        f"Upper-body points: {len(upper_body_data)}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    cv2.putText(
                        color_frame,
                        f"Source: {source}",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 200, 255),
                        2,
                        cv2.LINE_AA,
                    )

                    if save_json:
                        payload = {
                            "timestamp": time.time(),
                            "frame_id": frame_id,
                            "source": source,
                            "landmarks": upper_body_data,
                        }
                        with open(save_json, "w", encoding="utf-8") as file:
                            json.dump(payload, file, ensure_ascii=False, indent=2)

                cv2.imshow("MediaPipe Upper-Body Pose", color_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    finally:
        frame_source.close()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upper-body skeleton detection with MediaPipe Pose")
    parser.add_argument(
        "--source",
        type=str,
        default="webcam",
        choices=["webcam", "d435i"],
        help="Input source: webcam or d435i",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index. Used only when --source webcam")
    parser.add_argument("--width", type=int, default=1280, help="Frame width")
    parser.add_argument("--height", type=int, default=720, help="Frame height")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate (mainly for D435i)")
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.7,
        help="Detection confidence threshold (recommended: 0.6-0.8)",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.7,
        help="Tracking confidence threshold (recommended: 0.6-0.8)",
    )
    parser.add_argument(
        "--visibility-thr",
        type=float,
        default=0.5,
        help="Skip landmarks below this visibility score",
    )
    parser.add_argument(
        "--depth-radius",
        type=int,
        default=2,
        help="Neighborhood radius in pixels when sampling depth for each landmark",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Optional path. If provided, writes current upper-body landmarks to JSON",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pose(
        source=args.source,
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        visibility_thr=args.visibility_thr,
        depth_radius=args.depth_radius,
        save_json=args.save_json,
    )
