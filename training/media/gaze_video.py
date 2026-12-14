#!/usr/bin/env python3
"""
Batch-generate gaze-foveated videos for a whole directory of videos (multi-GPU).

For every video found under an input directory, this script:
  1. Runs GLC (Global-Local Correlation) gaze estimation to get a per-frame (x, y)
     gaze coordinate (see glc_simple_infer.py).
  2. Saves those coordinates to a CSV.
  3. Applies the gaze-centered hyperbolic foveation (see foveate.py) to every frame
     and writes the foveated video (NO gaze dot drawn).

The output directory mirrors the input directory's structure and preserves each
video's exact filename. For an input video:
    <input_dir>/sub/dir/clip.mp4
the outputs are:
    <output_dir>/sub/dir/clip.mp4                 # foveated video
    <output_dir>/sub/dir/clip_gaze_coords.csv     # per-frame gaze ('x,y' header)

Distributed: launch with torchrun to use multiple GPUs. Videos are sharded
round-robin across ranks, each rank loads its own GLC model on its own GPU and
shows its own progress bar. The job is resumable (existing outputs are skipped).

"""

import argparse
import os
from datetime import timedelta

# --- Map each distributed rank to its own GPU BEFORE importing torch. ---
# torchrun sets LOCAL_RANK/WORLD_SIZE. GLCGazeEstimator builds its model on the
# *current* CUDA device (and hardcodes set_device(0)), so to spread ranks across
# GPUs we make each rank see only its GPU as "cuda:0" via CUDA_VISIBLE_DEVICES.
# This respects a pre-set device subset (e.g. CUDA_VISIBLE_DEVICES=4,5,6,7).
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

from foveate import DEFAULT_LUT_SIZE, DEFAULT_RADIUS, foveate  # noqa: E402

from directories import check_media_roots
from glc_simple_infer import GLCGazeEstimator  # noqa: E402

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")

# Very high timeout: some videos may take a long time / a rank may hang, and we do
# not want collective ops (the final barrier) to abort the whole job prematurely.
DIST_TIMEOUT = timedelta(hours=8)


def setup_distributed():
    """Initialize the (gloo) process group from torchrun env vars, if world>1.

    We use gloo purely for the end-of-run barrier/coordination; the actual GLC
    compute runs on each rank's GPU independently. gloo avoids NCCL's own watchdog
    aborting early, so the 8h timeout fully applies even if a rank hangs.
    """
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="gloo", rank=rank, world_size=world_size, timeout=DIST_TIMEOUT)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)  # each rank sees exactly one GPU as device 0

    return rank, world_size, local_rank


def find_videos(input_dir, exts):
    """Return sorted [(abs_path, rel_path), ...] for every video under input_dir."""
    found = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            if name.lower().endswith(exts):
                abs_path = os.path.join(root, name)
                rel_path = os.path.relpath(abs_path, input_dir)
                found.append((abs_path, rel_path))
    return sorted(found, key=lambda t: t[1])


def write_foveated_video(in_video, out_video, coords, alpha, p, radius, lut_size):
    """Apply gaze foveation to every frame of in_video and write out_video (no dot)."""
    cap = cv2.VideoCapture(in_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(os.path.dirname(os.path.abspath(out_video)), exist_ok=True)
    writer = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        idx = min(i, len(coords) - 1) if len(coords) > 0 else None
        if idx is not None and np.all(np.isfinite(coords[idx])):
            gx, gy = float(coords[idx, 0]), float(coords[idx, 1])
            out_frame = foveate(frame, (gx, gy), alpha=alpha, p=p,
                                radius=radius, lut_size=lut_size)
        else:
            out_frame = frame

        if writer is None:
            h, w = out_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_video, fourcc, fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video writer: {out_video}")
        writer.write(out_frame)
        i += 1

    cap.release()
    if writer is not None:
        writer.release()
    if i != len(coords) or i == 0:
        raise ValueError(f"Decoded {i} frames for {len(coords)} gaze coordinates in {in_video}")


def main():
    ap = argparse.ArgumentParser(
        description="Batch-generate gaze-foveated videos mirroring an input directory.")
    ap.add_argument("input_dir", help="Directory containing the source videos.")
    ap.add_argument("output_dir", help="Mirror directory for foveated videos + CSVs.")
    # Foveation hyperparameters.
    ap.add_argument("--alpha", type=float, default=2.0,
                    help="Hyperbolic zoom strength (larger => stronger zoom).")
    ap.add_argument("--p", type=float, default=2.0,
                    help="Blend exponent (larger => zoom stays tighter on gaze).")
    ap.add_argument("--radius", type=float, default=DEFAULT_RADIUS,
                    help="Radial scale R in normalized units; beyond it = identity.")
    ap.add_argument("--lut-size", type=int, default=DEFAULT_LUT_SIZE,
                    help="Lookup-table resolution for the (exact) radial inverse.")
    # GLC / runtime options.
    ap.add_argument("--batch-size", type=int, default=16,
                    help="GLC inference batch size (number of 8-frame windows).")
    ap.add_argument("--device", default="cuda", help="Torch device for GLC.")
    ap.add_argument("--ckpt", required=True, help="GLC checkpoint path.")
    ap.add_argument("--cfg", required=True, help="GLC config path.")
    ap.add_argument("--exts", nargs="+", default=list(VIDEO_EXTS),
                    help="Video file extensions to include.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Reprocess videos even if outputs already exist.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most this many videos total (useful for testing).")
    args = ap.parse_args()
    check_media_roots(args.input_dir, args.output_dir)

    rank, world_size, local_rank = setup_distributed()

    try:
        exts = tuple(e.lower() if e.startswith(".") else "." + e.lower()
                     for e in args.exts)

        videos = find_videos(args.input_dir, exts)
        if args.limit is not None:
            videos = videos[:args.limit]
        # Round-robin shard across ranks (deterministic; every rank computes the
        # same sorted list, so no broadcast needed).
        assigned = videos[rank::world_size]

        if rank == 0:
            print(f"Found {len(videos)} video(s) under {args.input_dir}")
            print(f"world_size={world_size}; rank0 assigned={len(assigned)}")
        if not videos:
            return

        # Load GLC once per rank, on this rank's GPU.
        glc_kwargs = {"device": args.device}
        if args.ckpt:
            glc_kwargs["ckpt_path"] = args.ckpt
        if args.cfg:
            glc_kwargs["cfg_path"] = args.cfg
        estimator = GLCGazeEstimator(**glc_kwargs)

        n_done, n_skipped, n_failed = 0, 0, 0
        pbar = tqdm(assigned, total=len(assigned), desc=f"rank{rank}",
                    position=rank, leave=True, dynamic_ncols=True)
        for abs_path, rel_path in pbar:
            out_video = os.path.join(args.output_dir, rel_path)
            stem = os.path.splitext(os.path.basename(rel_path))[0]
            out_csv = os.path.join(os.path.dirname(out_video),
                                   f"{stem}_gaze_coords.csv")
            pbar.set_postfix_str(os.path.basename(rel_path))

            if not args.overwrite and os.path.exists(out_video) and os.path.exists(out_csv):
                n_skipped += 1
                continue

            try:
                # 1) GLC gaze (no visualization video).
                coords = estimator.estimate_gaze(
                    abs_path, batch_size=args.batch_size)

                # 2) Save the per-frame gaze CSV.
                os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
                np.savetxt(out_csv + ".tmp", coords, delimiter=",", header="x,y", comments="")

                # 3) Foveate and write the video (no gaze dot).
                write_foveated_video(abs_path, out_video + ".tmp.mp4", coords,
                                     args.alpha, args.p, args.radius, args.lut_size)
                os.replace(out_video + ".tmp.mp4", out_video)
                os.replace(out_csv + ".tmp", out_csv)
                n_done += 1
            except Exception as e:  # keep going through the shard on failures
                tqdm.write(f"[rank {rank}] FAILED {rel_path}: {type(e).__name__}: {e}")
                n_failed += 1

        pbar.close()
        print(f"[rank {rank}] done. {n_done} processed, {n_skipped} skipped, "
              f"{n_failed} failed.")

        # Wait for all ranks (tolerating a hung rank up to DIST_TIMEOUT).
        if dist.is_available() and dist.is_initialized():
            try:
                dist.barrier()
            except Exception as e:
                print(f"[rank {rank}] barrier failed/timed out: {e}")
        if n_failed:
            raise RuntimeError(f"{n_failed} video(s) failed on rank {rank}")
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
