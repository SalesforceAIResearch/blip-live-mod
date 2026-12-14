#!/usr/bin/env python3
"""Estimate per-frame gaze (GLC) for a directory tree of extracted RGB frames.

Each <root>/<clip>/%08d.jpg sequence produces one <out>/<clip>.csv with
an (x, y) pair per frame in native pixel coordinates. Use frames.py foveate
to render the gaze-centered frames.
"""

import argparse
import glob
import os
from datetime import timedelta

# Map each rank to its own GPU BEFORE importing torch (GLC hardcodes device 0).
_LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
if _WORLD_SIZE > 1:
    _visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if _visible:
        _ids = [x for x in _visible.split(",") if x != ""]
        if _LOCAL_RANK < len(_ids):
            os.environ["CUDA_VISIBLE_DEVICES"] = _ids[_LOCAL_RANK]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(_LOCAL_RANK)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from tqdm import tqdm  # noqa: E402

from directories import check_media_roots
from glc_simple_infer import GLCGazeEstimator  # noqa: E402

from slowfast.utils.utils import frame_softmax  # noqa: E402

DIST_TIMEOUT = timedelta(hours=8)


class FrameGazeEstimator(GLCGazeEstimator):
    """GLC estimator that reads an in-memory RGB frame sequence instead of a video."""

    @torch.no_grad()
    def estimate_from_frames(self, frames_rgb, fps, batch_size=16):
        """frames_rgb: (N,H,W,3) uint8 RGB -> coords (N,2) (x,y) in pixels."""
        N = len(frames_rgb)
        H, W = frames_rgb[0].shape[:2]
        scale, newH, newW, x0, y0 = self._resize_crop_params(H, W)

        clip_seconds = self.num_frames * self.sampling_rate / self.target_fps
        clip_len = max(self.num_frames, int(round(clip_seconds * fps)))
        starts = list(range(0, N, clip_len))
        window_indices = []
        for s in starts:
            e = min(s + clip_len - 1, N - 1)
            idx = np.linspace(s, e, self.num_frames).round().astype(int)
            window_indices.append(np.clip(idx, 0, N - 1))

        sum_xy = np.zeros((N, 2), dtype=np.float64)
        cnt = np.zeros(N, dtype=np.float64)
        for b in range(0, len(window_indices), batch_size):
            batch_idx = window_indices[b:b + batch_size]
            tensors = [self._preprocess_window(frames_rgb[idx], H, W) for idx in batch_idx]
            x = torch.stack(tensors, dim=0).to(self.device)      # (B,3,8,crop,crop)
            preds = self.model([x])
            preds = frame_softmax(preds, temperature=2)[:, 0].float().cpu().numpy()
            for k, idx in enumerate(batch_idx):
                coords = self._heatmap_to_orig_coords(preds[k], scale, x0, y0)
                for j, fi in enumerate(idx.tolist()):
                    sum_xy[fi] += coords[j]
                    cnt[fi] += 1.0

        have = np.where(cnt > 0)[0]
        avg = np.zeros((N, 2), dtype=np.float64)
        avg[have] = sum_xy[have] / cnt[have, None]
        allf = np.arange(N)
        out = np.empty((N, 2), dtype=np.float32)
        out[:, 0] = np.clip(np.interp(allf, have, avg[have, 0]), 0, W - 1)
        out[:, 1] = np.clip(np.interp(allf, have, avg[have, 1]), 0, H - 1)
        return out


def get_dist_info():
    return (int(os.environ.get("RANK", 0)),
            int(os.environ.get("WORLD_SIZE", 1)),
            int(os.environ.get("LOCAL_RANK", 0)))


def find_frame_dirs(root):
    rel = []
    for r, _, files in os.walk(root):
        if any(f.endswith(".jpg") for f in files):
            rel.append(os.path.relpath(r, root))
    return sorted(rel)


def load_frames_rgb(frame_paths):
    frames = []
    for fp in frame_paths:
        img = cv2.imread(fp)                       # BGR
        if img is None:
            raise RuntimeError(f"unreadable frame: {fp}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(frames, axis=0)


def main():
    ap = argparse.ArgumentParser(description="Per-frame GLC gaze for a tree of RGB frame dirs.")
    ap.add_argument("input_dir", help="Root of RGB frame dirs (<root>/<video_id>/*.jpg).")
    ap.add_argument("output_dir", help="Root for per-video gaze CSVs (mirrored).")
    ap.add_argument("--fps", type=float, default=4.0, help="FPS the frames were extracted at.")
    ap.add_argument("--batch-size", type=int, default=16, help="GLC windows per forward pass.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    check_media_roots(args.input_dir, args.output_dir)

    rank, world_size, local_rank = get_dist_info()
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size,
                                timeout=DIST_TIMEOUT)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    def csv_for(rel):
        return os.path.join(args.output_dir, rel + ".csv")

    def done(rel):
        c = csv_for(rel)
        if not os.path.isfile(c):
            return False
        n_in = len(glob.glob(os.path.join(args.input_dir, rel, "*.jpg")))
        try:
            n_out = sum(1 for _ in open(c)) - 1     # minus header
        except Exception:
            return False
        return n_out == n_in and n_in > 0

    all_rel = find_frame_dirs(args.input_dir)
    if args.limit is not None:
        all_rel = all_rel[:args.limit]
    assigned = all_rel[rank::world_size]
    my_rel = assigned if args.overwrite else [rel for rel in assigned if not done(rel)]
    print(f"[rank {rank}] {len(my_rel)} remaining of {len(assigned)} assigned clips", flush=True)
    if not all_rel:
        return

    glc_kwargs = {"device": args.device}
    if args.ckpt:
        glc_kwargs["ckpt_path"] = args.ckpt
    if args.cfg:
        glc_kwargs["cfg_path"] = args.cfg
    est = FrameGazeEstimator(**glc_kwargs)

    done_n = fail_n = 0
    for i, rel in enumerate(tqdm(my_rel, position=rank, desc=f"rank{rank}", dynamic_ncols=True)):
        frames = sorted(glob.glob(os.path.join(args.input_dir, rel, "*.jpg")))
        if not frames:
            continue
        out_csv = csv_for(rel)
        try:
            imgs = load_frames_rgb(frames)
            coords = est.estimate_from_frames(imgs, fps=args.fps, batch_size=args.batch_size)
            os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
            tmp = out_csv + ".tmp"
            np.savetxt(tmp, coords, delimiter=",", header="x,y", comments="")
            os.replace(tmp, out_csv)
            done_n += 1
        except Exception as e:
            tqdm.write(f"[rank {rank}] FAILED {rel}: {type(e).__name__}: {e}")
            fail_n += 1
    print(f"[rank {rank}] done. {done_n} processed, {fail_n} failed.", flush=True)

    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()
    if fail_n:
        raise RuntimeError(f"{fail_n} gaze extraction(s) failed on rank {rank}")


if __name__ == "__main__":
    main()
