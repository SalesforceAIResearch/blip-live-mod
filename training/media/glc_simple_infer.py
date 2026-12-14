#!/usr/bin/env python3
"""
Simple gaze inference for a single monocular RGB video using the GLC
(Global-Local Correlation) egocentric gaze estimation model.

The GLC model takes an 8-frame clip (3 x 8 x 256 x 256) and predicts, for each
of the 8 frames, a spatial probability heatmap (1 x 8 x 64 x 64). The 2D gaze
location for a frame is the peak (arg-max) of that frame's heatmap, mapped back
to the original video pixel coordinates.

To produce a gaze location for *every* frame of an arbitrary-length / arbitrary
fps video, we slide an 8-frame sampling window across the whole video (the
window spans ~2 s of real time to match the model's training distribution),
collect the sparse per-window predictions, and linearly interpolate them to all
frames.

"""


import numpy as np
import cv2
import torch
import decord

from slowfast.config.defaults import get_cfg
from slowfast.models import build_model
from slowfast.utils.utils import frame_softmax

# Normalization constants used during GLC training.
_MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
_STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)


class GLCGazeEstimator:
    def __init__(self, cfg_path, ckpt_path,
                 device="cuda", crop_size=256):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.crop_size = crop_size

        cfg = get_cfg()
        cfg.merge_from_file(cfg_path)
        cfg.NUM_GPUS = 1 if self.device.type == "cuda" else 0
        cfg.TRAIN.ENABLE = False
        cfg.TEST.ENABLE = True
        cfg.DATA.TRAIN_CROP_SIZE = crop_size
        cfg.DATA.TEST_CROP_SIZE = crop_size
        self.cfg = cfg
        self.num_frames = cfg.DATA.NUM_FRAMES          # 8
        self.sampling_rate = cfg.DATA.SAMPLING_RATE    # 8
        self.target_fps = cfg.DATA.TARGET_FPS          # 30

        if self.device.type == "cuda":
            torch.cuda.set_device(0)
        self.model = build_model(cfg)
        self._load_checkpoint(ckpt_path)
        self.model.eval()

    def _load_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        target = self.model.module if hasattr(self.model, "module") else self.model
        missing, unexpected = target.load_state_dict(sd, strict=False)
        if missing:
            print(f"[GLC] missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            print(f"[GLC] unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
        print(f"[GLC] loaded checkpoint: {ckpt_path}")

    # ------------------------------------------------------------------ #
    # preprocessing helpers
    # ------------------------------------------------------------------ #
    def _resize_crop_params(self, H, W):
        scale = self.crop_size / float(min(H, W))
        newH, newW = int(round(H * scale)), int(round(W * scale))
        x0 = (newW - self.crop_size) // 2
        y0 = (newH - self.crop_size) // 2
        return scale, newH, newW, x0, y0

    def _preprocess_window(self, frames_uint8, H, W):
        """frames_uint8: (T, H, W, 3) RGB uint8 -> (3, T, crop, crop) float tensor."""
        scale, newH, newW, x0, y0 = self._resize_crop_params(H, W)
        out = np.empty((frames_uint8.shape[0], self.crop_size, self.crop_size, 3),
                       dtype=np.float32)
        for i, fr in enumerate(frames_uint8):
            r = cv2.resize(fr, (newW, newH), interpolation=cv2.INTER_LINEAR)
            r = r[y0:y0 + self.crop_size, x0:x0 + self.crop_size, :]
            out[i] = r.astype(np.float32) / 255.0
        out = (out - _MEAN) / _STD
        t = torch.from_numpy(out).permute(3, 0, 1, 2).contiguous()  # C,T,H,W
        return t

    def _heatmap_to_orig_coords(self, hm, scale, x0, y0):
        """hm: (T, h, w) softmax heatmap -> (T, 2) (x, y) in original pixels."""
        T, h, w = hm.shape
        flat = hm.reshape(T, -1)
        idx = flat.argmax(axis=1)
        rows = (idx // w).astype(np.float32)
        cols = (idx % w).astype(np.float32)
        # center of the heatmap cell, scaled to crop-space pixels
        cx = (cols + 0.5) / w * self.crop_size
        cy = (rows + 0.5) / h * self.crop_size
        X = (cx + x0) / scale
        Y = (cy + y0) / scale
        return np.stack([X, Y], axis=1)

    # ------------------------------------------------------------------ #
    # main entry point
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def estimate_gaze(self, video_path, clip_seconds=None, batch_size=16):
        """
        Returns coords: np.ndarray (num_frames, 2) of (x, y) gaze in original
        pixel coordinates.
        """
        vr = decord.VideoReader(video_path, num_threads=4)
        N = len(vr)
        fps = float(vr.get_avg_fps()) or 30.0
        H, W, _ = vr[0].shape
        scale, newH, newW, x0, y0 = self._resize_crop_params(H, W)

        # temporal span of the 8-frame clip in real seconds (model default 2.13s)
        if clip_seconds is None:
            clip_seconds = self.num_frames * self.sampling_rate / self.target_fps
        clip_len = max(self.num_frames, int(round(clip_seconds * fps)))

        # window start positions tiling the whole video
        starts = list(range(0, N, clip_len))
        # build the 8 sampled source-frame indices for each window
        window_indices = []
        for s in starts:
            e = min(s + clip_len - 1, N - 1)
            idx = np.linspace(s, e, self.num_frames).round().astype(int)
            idx = np.clip(idx, 0, N - 1)
            window_indices.append(idx)

        # accumulate predictions per source frame
        sum_xy = np.zeros((N, 2), dtype=np.float64)
        cnt = np.zeros(N, dtype=np.float64)

        for b in range(0, len(window_indices), batch_size):
            batch_idx = window_indices[b:b + batch_size]
            # unique sorted union of frames to read for this batch
            flat_needed = np.unique(np.concatenate(batch_idx))
            frames = vr.get_batch(flat_needed).asnumpy()  # (M, H, W, 3) RGB
            lut = {f: j for j, f in enumerate(flat_needed.tolist())}

            tensors = []
            for idx in batch_idx:
                fr = frames[[lut[i] for i in idx.tolist()]]
                tensors.append(self._preprocess_window(fr, H, W))
            x = torch.stack(tensors, dim=0).to(self.device)  # (B,3,8,crop,crop)

            preds = self.model([x])                  # (B,1,8,h,w)
            preds = frame_softmax(preds, temperature=2)
            preds = preds[:, 0].float().cpu().numpy()  # (B,8,h,w)

            for k, idx in enumerate(batch_idx):
                coords = self._heatmap_to_orig_coords(preds[k], scale, x0, y0)
                for j, fi in enumerate(idx.tolist()):
                    sum_xy[fi] += coords[j]
                    cnt[fi] += 1.0

        # interpolate to every frame
        have = np.where(cnt > 0)[0]
        avg = np.zeros((N, 2), dtype=np.float64)
        avg[have] = sum_xy[have] / cnt[have, None]
        all_f = np.arange(N)
        coords = np.empty((N, 2), dtype=np.float32)
        coords[:, 0] = np.interp(all_f, have, avg[have, 0])
        coords[:, 1] = np.interp(all_f, have, avg[have, 1])
        coords[:, 0] = np.clip(coords[:, 0], 0, W - 1)
        coords[:, 1] = np.clip(coords[:, 1], 0, H - 1)

        return coords
