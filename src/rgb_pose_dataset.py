"""Paired pose .npy + RGB mp4 frames for photoreal training."""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.pose_condition import render_pose_condition
from src.pose_io import NUM_POINTS

ROOT = Path(__file__).resolve().parents[1]
PAT = re.compile(r"^(?P<vid>.+)_(?P<utt>\d+)-\d+-rgb_front$")


def _to_tensor(arr_uint8):
    arr = np.asarray(arr_uint8, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _resize_rgb(frame, size):
    img = Image.fromarray(frame).convert("RGB").resize((size, size), Image.BILINEAR)
    return _to_tensor(np.asarray(img))


def _pose_canvas(pose_frame, size):
    canvas = render_pose_condition(pose_frame, width=size, height=size)
    return _to_tensor(canvas)


def _load_ref_tensor(ref_path: Path, size: int):
    img = Image.open(ref_path).convert("RGB").resize((size, size), Image.BILINEAR)
    return _to_tensor(np.asarray(img))


def _read_rgb_frame(video_path: Path, t_frac: float):
    """Read one RGB frame at fractional position [0,1] via OpenCV or imageio."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("cv2 open failed")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idx = int(min(max(t_frac, 0.0), 1.0) * max(n - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError("cv2 read failed")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        import imageio.v2 as imageio

        reader = imageio.get_reader(video_path)
        try:
            meta = reader.get_meta_data()
            n = int(meta.get("nframes") or 0)
            if n <= 0:
                frames = [f for f in reader]
                n = len(frames)
                idx = int(min(max(t_frac, 0.0), 1.0) * max(n - 1, 0))
                return frames[idx]
            idx = int(min(max(t_frac, 0.0), 1.0) * max(n - 1, 0))
            return reader.get_data(idx)
        finally:
            reader.close()


class PoseRGBDataset(Dataset):
    """Frame pairs. Optionally lock to one signer + appearance reference (6-ch input)."""

    def __init__(
        self,
        index_csv,
        rgb_dir,
        image_size=256,
        frames_per_clip=4,
        max_clips=0,
        random_frame=True,
        video_id: str = "",
        ref_image: str | Path | None = None,
    ):
        self.image_size = image_size
        self.frames_per_clip = frames_per_clip
        self.random_frame = random_frame
        self.rgb_dir = Path(rgb_dir)
        self.ref_tensor = None
        if ref_image:
            self.ref_tensor = _load_ref_tensor(Path(ref_image), image_size)

        self.rows = []
        with Path(index_csv).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row["sentence_name"]
                if video_id:
                    m = PAT.match(name)
                    if not m or m.group("vid") != video_id:
                        continue
                pose_path = ROOT / row["path"]
                video = self.rgb_dir / f"{name}.mp4"
                if pose_path.exists() and video.exists():
                    self.rows.append({"name": name, "pose": pose_path, "video": video})
        if max_clips > 0:
            self.rows = self.rows[:max_clips]
        if not self.rows:
            raise FileNotFoundError(
                f"No paired pose/RGB clips from {index_csv} / {rgb_dir} "
                f"(video_id={video_id!r})"
            )
        self.samples = []
        for clip_i, _ in enumerate(self.rows):
            for f_i in range(frames_per_clip):
                self.samples.append((clip_i, f_i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        clip_i, f_i = self.samples[index]
        row = self.rows[clip_i]
        pose = np.load(row["pose"]).astype(np.float32)
        if pose.ndim != 3 or pose.shape[1] != NUM_POINTS:
            raise ValueError(f"Bad pose {row['pose']} shape={pose.shape}")

        n_pose = pose.shape[0]
        if self.random_frame:
            frac = random.random()
        else:
            frac = f_i / max(self.frames_per_clip - 1, 1)
        t_pose = int(frac * max(n_pose - 1, 0))
        rgb = _read_rgb_frame(row["video"], frac)

        pose_img = _pose_canvas(pose[t_pose], self.image_size)
        rgb_img = _resize_rgb(rgb, self.image_size)
        if self.ref_tensor is not None:
            cond = torch.cat([pose_img, self.ref_tensor], dim=0)  # 6,H,W
        else:
            cond = pose_img
        return {"pose": cond, "rgb": rgb_img, "name": row["name"]}
