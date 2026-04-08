import argparse
import json
import random
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "PyTorch is required. Please install it first, for example: pip install torch"
    ) from exc


UPPER_BODY_LANDMARK_IDS = [
    0,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
]

UPPER_BODY_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (0, 7), (0, 8),
    (9, 10),
]

TARGET_LABELS = ["empty", "left_handshake", "right_handshake", "wave"]
LABEL_ALIAS = {
    "idle": "empty",
    "none": "empty",
    "empty": "empty",
    "left_handshake": "left_handshake",
    "right_handshake": "right_handshake",
    "wave": "wave",
}


def get_pose_api():
    pose_module = None
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        pose_module = mp.solutions.pose
    else:
        try:
            from mediapipe.python.solutions import pose as mp_pose  # type: ignore

            pose_module = mp_pose
        except Exception as exc:
            raise RuntimeError(
                "Cannot find MediaPipe Pose API. Install official package: pip install mediapipe==0.10.14"
            ) from exc

    if not hasattr(pose_module, "Pose"):
        raise RuntimeError(
            "MediaPipe Pose API unavailable in current install. Try: pip install --upgrade mediapipe==0.10.14"
        )

    return pose_module


def canonical_label(raw_label: str, map_clap_to_wave: bool) -> Optional[str]:
    name = raw_label.strip().lower()
    if name == "clap" and map_clap_to_wave:
        name = "wave"
    return LABEL_ALIAS.get(name)


def load_depth_frames(npz_path: Path) -> Optional[np.ndarray]:
    if not npz_path.exists():
        return None

    data = np.load(npz_path)
    if len(data.files) == 0:
        return None

    key = "depth" if "depth" in data.files else data.files[0]
    depth = data[key].astype(np.float32)

    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    if depth.ndim != 3:
        return None

    max_v = float(np.nanmax(depth)) if depth.size else 0.0
    if max_v > 100.0:
        depth *= 0.001

    return depth


def sample_depth(depth_frame: Optional[np.ndarray], x: int, y: int, radius: int) -> Tuple[float, float]:
    if depth_frame is None:
        return 0.0, 0.0

    h, w = depth_frame.shape
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))

    x0 = max(0, x - radius)
    x1 = min(w, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(h, y + radius + 1)

    patch = depth_frame[y0:y1, x0:x1]
    valid = patch[(patch > 0.05) & (patch < 10.0)]
    if valid.size == 0:
        return 0.0, 0.0

    return float(np.median(valid)), 1.0


def draw_upper_body(image: np.ndarray, landmarks, visibility_thr: float) -> None:
    h, w, _ = image.shape

    for start, end in UPPER_BODY_CONNECTIONS:
        a = landmarks[start]
        b = landmarks[end]
        if a.visibility < visibility_thr or b.visibility < visibility_thr:
            continue
        x1, y1 = int(a.x * w), int(a.y * h)
        x2, y2 = int(b.x * w), int(b.y * h)
        cv2.line(image, (x1, y1), (x2, y2), (40, 220, 60), 2, cv2.LINE_AA)

    for idx in UPPER_BODY_LANDMARK_IDS:
        p = landmarks[idx]
        if p.visibility < visibility_thr:
            continue
        x, y = int(p.x * w), int(p.y * h)
        cv2.circle(image, (x, y), 4, (255, 220, 0), -1, cv2.LINE_AA)


def extract_frame_feature(
    landmarks,
    frame_width: int,
    frame_height: int,
    depth_frame: Optional[np.ndarray],
    depth_radius: int,
) -> np.ndarray:
    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    center_x = (left_shoulder.x + right_shoulder.x) * 0.5
    center_y = (left_shoulder.y + right_shoulder.y) * 0.5

    shoulder_dist = np.hypot(left_shoulder.x - right_shoulder.x, left_shoulder.y - right_shoulder.y)
    scale = max(float(shoulder_dist), 1e-3)

    features: List[float] = []
    for idx in UPPER_BODY_LANDMARK_IDS:
        lm = landmarks[idx]
        px = int(lm.x * frame_width)
        py = int(lm.y * frame_height)

        depth_value, depth_valid = sample_depth(depth_frame, px, py, depth_radius)

        features.extend(
            [
                float((lm.x - center_x) / scale),
                float((lm.y - center_y) / scale),
                float(lm.z / scale),
                float(lm.visibility),
                depth_value,
                depth_valid,
            ]
        )

    return np.asarray(features, dtype=np.float32)


def read_video_frames(video_path: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()
    return frames


def sample_indices(num_frames: int, seq_len: int) -> np.ndarray:
    if num_frames <= 0:
        return np.zeros((seq_len,), dtype=np.int32)
    if num_frames == 1:
        return np.zeros((seq_len,), dtype=np.int32)
    return np.linspace(0, num_frames - 1, seq_len).round().astype(np.int32)


def extract_sequence_features(
    pose,
    color_video_path: Path,
    depth_frames: Optional[np.ndarray],
    seq_len: int,
    depth_radius: int,
) -> Optional[np.ndarray]:
    color_frames = read_video_frames(color_video_path)
    if not color_frames:
        return None

    idxs = sample_indices(len(color_frames), seq_len)
    feature_dim = len(UPPER_BODY_LANDMARK_IDS) * 6
    zero_feature = np.zeros((feature_dim,), dtype=np.float32)

    seq_features: List[np.ndarray] = []
    last_feature: Optional[np.ndarray] = None

    for idx in idxs:
        frame = color_frames[int(idx)]
        h, w, _ = frame.shape

        depth_frame = None
        if depth_frames is not None and depth_frames.shape[0] > 0:
            depth_idx = int(min(idx, depth_frames.shape[0] - 1))
            depth_frame = depth_frames[depth_idx]

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        out = pose.process(frame_rgb)

        if out.pose_landmarks:
            feat = extract_frame_feature(
                landmarks=out.pose_landmarks.landmark,
                frame_width=w,
                frame_height=h,
                depth_frame=depth_frame,
                depth_radius=depth_radius,
            )
            last_feature = feat
            seq_features.append(feat)
        else:
            if last_feature is None:
                seq_features.append(zero_feature.copy())
            else:
                seq_features.append(last_feature.copy())

    return np.stack(seq_features, axis=0).astype(np.float32)


def collect_items(
    video_root: Path,
    deepvideo_root: Path,
    map_clap_to_wave: bool,
    max_samples_per_class: int,
    seed: int,
) -> List[Tuple[str, Path, Optional[Path]]]:
    grouped: Dict[str, List[Tuple[str, Path, Optional[Path]]]] = defaultdict(list)

    if video_root.exists():
        for label_dir in sorted(video_root.iterdir()):
            if not label_dir.is_dir():
                continue
            label = canonical_label(label_dir.name, map_clap_to_wave)
            if label not in TARGET_LABELS:
                continue
            for video_file in sorted(label_dir.glob("*.mp4")):
                grouped[label].append((label, video_file, None))

    if deepvideo_root.exists():
        for dataset_dir in sorted(deepvideo_root.iterdir()):
            if not dataset_dir.is_dir():
                continue
            for label_dir in sorted(dataset_dir.iterdir()):
                if not label_dir.is_dir():
                    continue

                label = canonical_label(label_dir.name, map_clap_to_wave)
                if label not in TARGET_LABELS:
                    continue

                for clip_dir in sorted(label_dir.glob("clip_*")):
                    color_video = clip_dir / "color.mp4"
                    depth_npz = clip_dir / "depth.npz"
                    if color_video.exists():
                        grouped[label].append((label, color_video, depth_npz if depth_npz.exists() else None))

    rng = random.Random(seed)
    final_items: List[Tuple[str, Path, Optional[Path]]] = []

    for label in TARGET_LABELS:
        samples = grouped.get(label, [])
        rng.shuffle(samples)
        if max_samples_per_class > 0:
            samples = samples[:max_samples_per_class]
        final_items.extend(samples)

    rng.shuffle(final_items)
    return final_items


def save_feature_cache(cache_path: Path, x: np.ndarray, y: np.ndarray, class_names: List[str], seq_len: int) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        x=x,
        y=y,
        class_names=np.asarray(class_names),
        seq_len=np.asarray([seq_len], dtype=np.int32),
    )


def load_feature_cache(cache_path: Path, class_names: List[str], seq_len: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not cache_path.exists():
        return None

    try:
        cache = np.load(cache_path, allow_pickle=True)
        cached_classes = cache["class_names"].tolist()
        cached_seq_len = int(cache["seq_len"][0])
        if cached_classes != class_names or cached_seq_len != seq_len:
            return None

        x = cache["x"].astype(np.float32)
        y = cache["y"].astype(np.int64)
        return x, y
    except Exception:
        return None


def build_dataset(
    video_root: Path,
    deepvideo_root: Path,
    seq_len: int,
    depth_radius: int,
    map_clap_to_wave: bool,
    max_samples_per_class: int,
    seed: int,
    cache_path: Path,
    rebuild_cache: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    class_to_idx = {name: idx for idx, name in enumerate(TARGET_LABELS)}

    if not rebuild_cache:
        cached = load_feature_cache(cache_path, TARGET_LABELS, seq_len)
        if cached is not None:
            print(f"[Info] Loaded cached features: {cache_path}")
            return cached

    items = collect_items(
        video_root=video_root,
        deepvideo_root=deepvideo_root,
        map_clap_to_wave=map_clap_to_wave,
        max_samples_per_class=max_samples_per_class,
        seed=seed,
    )
    if not items:
        raise RuntimeError("No training clips found. Check data/video and data/deepvideo folders.")

    print(f"[Info] Total clips selected: {len(items)}")
    counts = Counter([label for label, _, _ in items])
    print(f"[Info] Per-class clips: {dict(counts)}")

    pose_module = get_pose_api()

    x_list: List[np.ndarray] = []
    y_list: List[int] = []

    with pose_module.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        for i, (label, color_video, depth_npz) in enumerate(items, start=1):
            depth_frames = load_depth_frames(depth_npz) if depth_npz is not None else None

            seq_feature = extract_sequence_features(
                pose=pose,
                color_video_path=color_video,
                depth_frames=depth_frames,
                seq_len=seq_len,
                depth_radius=depth_radius,
            )
            if seq_feature is None:
                continue

            x_list.append(seq_feature)
            y_list.append(class_to_idx[label])

            if i % 50 == 0:
                print(f"[Info] Processed clips: {i}/{len(items)}")

    if not x_list:
        raise RuntimeError("No valid training sequences extracted.")

    x = np.stack(x_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)

    save_feature_cache(cache_path, x, y, TARGET_LABELS, seq_len)
    print(f"[Info] Saved feature cache: {cache_path}")
    return x, y


def stratified_split(y: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices_by_class: Dict[int, np.ndarray] = {}
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        indices_by_class[int(cls)] = idxs

    train_idx: List[int] = []
    val_idx: List[int] = []

    for cls, idxs in indices_by_class.items():
        if len(idxs) < 2:
            train_idx.extend(idxs.tolist())
            continue

        val_n = int(round(len(idxs) * val_ratio))
        val_n = max(1, min(len(idxs) - 1, val_n))

        val_idx.extend(idxs[:val_n].tolist())
        train_idx.extend(idxs[val_n:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


class ActionDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float().permute(0, 2, 1)
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


class Action1DCNN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.net(x)
        return self.head(x)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)

            total_loss += float(loss.item()) * int(xb.size(0))
            preds = torch.argmax(logits, dim=1)
            total_correct += int((preds == yb).sum().item())
            total_count += int(xb.size(0))

    if total_count == 0:
        return 0.0, 0.0

    return total_loss / total_count, total_correct / total_count


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    val_ratio: float,
    seed: int,
    model_path: Path,
) -> Dict[str, float]:
    train_idx, val_idx = stratified_split(y, val_ratio=val_ratio, seed=seed)

    if len(train_idx) == 0:
        raise RuntimeError("Training split is empty. Need more data.")

    x_train = x[train_idx]
    y_train = y[train_idx]
    x_val = x[val_idx] if len(val_idx) > 0 else x[train_idx[:1]]
    y_val = y[val_idx] if len(val_idx) > 0 else y[train_idx[:1]]

    train_ds = ActionDataset(x_train, y_train)
    val_ds = ActionDataset(x_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    input_dim = int(x.shape[2])
    num_classes = int(len(TARGET_LABELS))

    model = Action1DCNN(input_dim=input_dim, num_classes=num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * int(xb.size(0))
            preds = torch.argmax(logits, dim=1)
            running_correct += int((preds == yb).sum().item())
            running_count += int(xb.size(0))

        train_loss = running_loss / max(running_count, 1)
        train_acc = running_correct / max(running_count, 1)
        val_loss, val_acc = evaluate_model(model, val_loader, device)

        print(
            f"[Epoch {epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": best_state,
        "class_names": TARGET_LABELS,
        "seq_len": int(x.shape[1]),
        "input_dim": int(x.shape[2]),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(payload, model_path)
    print(f"[Info] Saved model: {model_path}")

    return {
        "best_val_acc": float(best_val_acc),
        "train_samples": float(len(train_idx)),
        "val_samples": float(len(val_idx)),
    }


def load_model_for_inference(model_path: Path) -> Tuple[nn.Module, List[str], int, int, torch.device]:
    if not model_path.exists():
        raise RuntimeError(f"Model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")
    class_names = list(checkpoint["class_names"])
    seq_len = int(checkpoint["seq_len"])
    input_dim = int(checkpoint["input_dim"])

    model = Action1DCNN(input_dim=input_dim, num_classes=len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return model, class_names, seq_len, input_dim, device


class RealSenseSource:
    def __init__(self, width: int, height: int, fps: int):
        try:
            import pyrealsense2 as rs  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "pyrealsense2 is required for D435i. Install it first: pip install pyrealsense2"
            ) from exc

        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        if not color_frame or not depth_frame:
            return False, None, None

        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth_m = depth_raw * self.depth_scale

        return True, color, depth_m

    def close(self) -> None:
        self.pipeline.stop()


def run_realtime_d435i(
    model_path: Path,
    width: int,
    height: int,
    fps: int,
    depth_radius: int,
    visibility_thr: float,
    min_detection_confidence: float,
    min_tracking_confidence: float,
    smooth_window: int,
    force_empty_thr: float,
) -> None:
    model, class_names, seq_len, input_dim, device = load_model_for_inference(model_path)
    expected_input_dim = len(UPPER_BODY_LANDMARK_IDS) * 6
    if input_dim != expected_input_dim:
        raise RuntimeError(
            f"Model input_dim={input_dim} mismatches expected={expected_input_dim}. Retrain the model."
        )

    source = RealSenseSource(width=width, height=height, fps=fps)
    pose_module = get_pose_api()

    seq_buffer: deque[np.ndarray] = deque(maxlen=seq_len)
    pred_buffer: deque[int] = deque(maxlen=max(1, smooth_window))

    try:
        with pose_module.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        ) as pose:
            last_time = time.time()

            while True:
                ok, color_frame, depth_frame = source.read()
                if not ok or color_frame is None:
                    print("Failed to read frame from D435i. Exiting.")
                    break

                h, w, _ = color_frame.shape
                frame_rgb = cv2.cvtColor(color_frame, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                output = pose.process(frame_rgb)

                if output.pose_landmarks:
                    landmarks = output.pose_landmarks.landmark
                    draw_upper_body(color_frame, landmarks, visibility_thr=visibility_thr)
                    feat = extract_frame_feature(
                        landmarks=landmarks,
                        frame_width=w,
                        frame_height=h,
                        depth_frame=depth_frame,
                        depth_radius=depth_radius,
                    )
                else:
                    feat = np.zeros((expected_input_dim,), dtype=np.float32)

                seq_buffer.append(feat)

                action_name = "warming_up"
                conf_value = 0.0

                if len(seq_buffer) == seq_len:
                    seq_np = np.stack(list(seq_buffer), axis=0).astype(np.float32)
                    x = torch.from_numpy(seq_np).unsqueeze(0).permute(0, 2, 1).to(device)
                    with torch.no_grad():
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

                    pred_idx = int(np.argmax(probs))
                    pred_conf = float(probs[pred_idx])
                    pred_buffer.append(pred_idx)

                    voted_idx = Counter(pred_buffer).most_common(1)[0][0]
                    action_name = class_names[voted_idx]
                    conf_value = pred_conf

                    if conf_value < force_empty_thr:
                        action_name = "empty"

                now = time.time()
                fps_est = 1.0 / max(now - last_time, 1e-6)
                last_time = now

                cv2.putText(
                    color_frame,
                    f"Action: {action_name} ({conf_value:.2f})",
                    (18, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    color_frame,
                    f"FPS: {fps_est:.1f}",
                    (18, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("D435i + MediaPipe + 1D-CNN", color_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    finally:
        source.close()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 1D-CNN action classifier and run D435i realtime recognition")

    parser.add_argument("--video-root", type=str, default="data/video", help="Path to RGB video dataset")
    parser.add_argument("--deepvideo-root", type=str, default="data/deepvideo", help="Path to depth clip dataset")

    parser.add_argument("--seq-len", type=int, default=20, help="Frames per sample sequence")
    parser.add_argument("--depth-radius", type=int, default=2, help="Depth sampling radius in pixels")
    parser.add_argument("--map-clap-to-wave", action="store_true", help="Map 'clap' samples to 'wave'")
    parser.add_argument("--max-samples-per-class", type=int, default=300, help="0 means use all samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--feature-cache", type=str, default="artifacts/features_cache.npz", help="Cached extracted features")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuilding feature cache")

    parser.add_argument("--model-path", type=str, default="artifacts/action_1dcnn.pt", help="Saved model path")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=18, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio")

    parser.add_argument("--skip-train", action="store_true", help="Skip training and load an existing model")
    parser.add_argument("--skip-realtime", action="store_true", help="Only train, do not run realtime inference")

    parser.add_argument("--width", type=int, default=640, help="D435i width")
    parser.add_argument("--height", type=int, default=480, help="D435i height")
    parser.add_argument("--fps", type=int, default=30, help="D435i fps")
    parser.add_argument("--visibility-thr", type=float, default=0.5, help="Pose visibility threshold for drawing")
    parser.add_argument("--min-detection-confidence", type=float, default=0.6, help="Pose detection confidence")
    parser.add_argument("--min-tracking-confidence", type=float, default=0.6, help="Pose tracking confidence")
    parser.add_argument("--smooth-window", type=int, default=5, help="Prediction smoothing window")
    parser.add_argument("--force-empty-thr", type=float, default=0.45, help="Force output empty when confidence below threshold")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    video_root = Path(args.video_root)
    deepvideo_root = Path(args.deepvideo_root)
    feature_cache = Path(args.feature_cache)
    model_path = Path(args.model_path)

    if not args.skip_train:
        x, y = build_dataset(
            video_root=video_root,
            deepvideo_root=deepvideo_root,
            seq_len=args.seq_len,
            depth_radius=args.depth_radius,
            map_clap_to_wave=args.map_clap_to_wave,
            max_samples_per_class=args.max_samples_per_class,
            seed=args.seed,
            cache_path=feature_cache,
            rebuild_cache=args.rebuild_cache,
        )

        stats = train_model(
            x=x,
            y=y,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            val_ratio=args.val_ratio,
            seed=args.seed,
            model_path=model_path,
        )

        print(
            "[Info] Training done. "
            f"best_val_acc={stats['best_val_acc']:.4f}, "
            f"train_samples={int(stats['train_samples'])}, "
            f"val_samples={int(stats['val_samples'])}"
        )

    if not args.skip_realtime:
        run_realtime_d435i(
            model_path=model_path,
            width=args.width,
            height=args.height,
            fps=args.fps,
            depth_radius=args.depth_radius,
            visibility_thr=args.visibility_thr,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
            smooth_window=args.smooth_window,
            force_empty_thr=args.force_empty_thr,
        )


if __name__ == "__main__":
    main()
