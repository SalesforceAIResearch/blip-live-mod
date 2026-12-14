"""Generate source-FPS relative depth videos with Depth Anything V2."""

import argparse
import os
from datetime import timedelta

import cv2
import matplotlib
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from depth_anything_v2.dpt import DepthAnythingV2

from directories import check_media_roots


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}

DEFAULT_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpg', '.mpeg'}


def get_dist_info():
    """Return (rank, local_rank, world_size) from the torchrun environment."""
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    return rank, local_rank, world_size


def find_videos(input_dir, extensions):
    """Return a sorted list of video paths relative to input_dir (deterministic)."""
    rel_paths = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            if os.path.splitext(name)[1].lower() in extensions:
                abs_path = os.path.join(root, name)
                rel_paths.append(os.path.relpath(abs_path, input_dir))
    return sorted(rel_paths)


def build_model(args, device):
    model = DepthAnythingV2(**MODEL_CONFIGS[args.encoder])
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def process_video(model, in_path, out_path, args, cmap, position, desc):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise OSError(f'Could not open {in_path}')

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    if not frame_rate or frame_rate <= 0:
        frame_rate = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = None

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Write to a temp file and atomically rename on success, so a killed job
    # never leaves a truncated/corrupt file at out_path (and the resume-skip
    # below won't mistake a partial write for a completed video).
    tmp_path = out_path + '.tmp.mp4'
    writer = cv2.VideoWriter(
        tmp_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        frame_rate,
        (frame_width, frame_height),
    )

    if not writer.isOpened():
        raise OSError(f"Could not open video writer: {tmp_path}")
    pbar = tqdm(
        total=total_frames, desc=desc, unit='f',
        position=position, leave=False, dynamic_ncols=True,
    )
    n_frames = 0
    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        depth = model.infer_image(raw_frame, args.input_size)
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-8:
            depth = (depth - d_min) / (d_max - d_min) * 255.0
        else:
            depth = np.zeros_like(depth)
        depth = depth.astype(np.uint8)

        if args.grayscale:
            depth_vis = np.repeat(depth[..., np.newaxis], 3, axis=-1)
        else:
            depth_vis = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)

        writer.write(depth_vis)
        n_frames += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()
    if n_frames == 0 or (total_frames and n_frames != total_frames):
        raise ValueError(f"{in_path}: decoded {n_frames} frames (expected {total_frames})")
    os.replace(tmp_path, out_path)  # atomic on the same filesystem
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description='Distributed (torchrun) RGB->depth video conversion with Depth Anything V2.'
    )
    parser.add_argument('input_dir', type=str, help='Directory containing RGB videos (searched recursively).')
    parser.add_argument('output_dir', type=str, help='Directory to write depth videos (structure is mirrored).')
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to the .pth checkpoint. Defaults to checkpoints/depth_anything_v2_<encoder>.pth')
    parser.add_argument('--input-size', type=int, default=518,
                        help='Inference resolution; larger = more detail, slower.')
    parser.add_argument('--color', dest='grayscale', action='store_false',
                        help='Save the Spectral color map instead of grayscale depth (default: grayscale).')
    parser.set_defaults(grayscale=True)
    parser.add_argument('--extensions', type=str, default=None,
                        help='Comma separated list of video extensions to look for, e.g. "mp4,mov".')
    parser.add_argument('--overwrite', action='store_true',
                        help='Re-process videos even if the output already exists.')
    parser.add_argument('--limit', type=int, default=None,
                        help='Only consider the first N videos (across all ranks; useful for testing).')
    args = parser.parse_args()
    check_media_roots(args.input_dir, args.output_dir)

    if args.checkpoint is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.checkpoint = os.path.join(script_dir, 'checkpoints', f'depth_anything_v2_{args.encoder}.pth')
    return args


def main():
    args = parse_args()
    rank, local_rank, world_size = get_dist_info()

    # Bring up a process group only for the final summary reduction. gloo keeps
    # this off the GPUs and avoids any NCCL coupling with the inference work.
    use_dist = world_size > 1
    if use_dist:
        # Large timeout so the final reduce/barrier tolerates ranks finishing at
        # different times (videos vary in length); default gloo timeout is 30 min.
        dist.init_process_group(backend='gloo', timeout=timedelta(hours=24))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f'cuda:{local_rank}'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    if args.extensions is None:
        extensions = DEFAULT_VIDEO_EXTS
    else:
        extensions = {('.' + e.lower().lstrip('.')) for e in args.extensions.split(',') if e.strip()}

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    if rank == 0:
        print(f'[rank 0] world_size={world_size}  encoder={args.encoder}  '
              f'grayscale={args.grayscale}  device={device}', flush=True)
        print(f'[rank 0] checkpoint={args.checkpoint}', flush=True)

    model = build_model(args, device)
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')

    def out_path_for(rel):
        return os.path.join(args.output_dir, os.path.splitext(rel)[0] + '.mp4')

    all_rel = find_videos(args.input_dir, extensions)
    if args.limit is not None:
        all_rel = all_rel[:args.limit]

    my_rel = all_rel[rank::world_size]

    processed = skipped = 0
    for i, rel in enumerate(my_rel):
        in_path = os.path.join(args.input_dir, rel)
        out_path = out_path_for(rel)  # mp4v codec -> .mp4 container

        if (not args.overwrite) and os.path.isfile(out_path):
            skipped += 1
            continue

        desc = f'[gpu {rank}] {i + 1}/{len(my_rel)} {os.path.basename(rel)[:28]}'
        if process_video(model, in_path, out_path, args, cmap, position=rank, desc=desc):
            processed += 1

    # Aggregate counts so rank 0 can print a single clean summary.
    if use_dist:
        counts = torch.tensor([processed, skipped, len(my_rel)], dtype=torch.long)
        dist.reduce(counts, dst=0, op=dist.ReduceOp.SUM)
        dist.barrier()
        if rank == 0:
            p, s, t = counts.tolist()
            print(f'\n[rank 0] All ranks done. processed={p}, skipped={s}, total={t}', flush=True)
        dist.destroy_process_group()
    else:
        print(f'\nDone. processed={processed}, skipped={skipped}, total={len(my_rel)}', flush=True)


if __name__ == '__main__':
    main()
