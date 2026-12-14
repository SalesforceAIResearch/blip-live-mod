"""Resumable 4-fps RGB MP4 encoding from the exact LLaVA-Exo training JPEGs.

The depth manifest defines clip identity and frame count. Never resample the
original source videos: frame i in these MP4s must match frame i in the depth
MP4s. A video is published only after count/FPS/decode checks pass.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading

import cv2

from directories import check_media_roots


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_paths(directory: Path, expected: int) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    frames = sorted(path for path in directory.iterdir() if path.suffix.lower() == '.jpg')
    if (len(frames) != expected or frames[0].name != '00000001.jpg'
            or frames[-1].name != f'{expected:08d}.jpg'):
        raise ValueError(f'{directory}: expected {expected} sequential JPEGs')
    return frames


def video_info(path: Path, expected: int) -> dict | None:
    if not path.is_file() or path.stat().st_size < 1024:
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if count != expected or abs(fps - 4.0) > 0.01 or width <= 0 or height <= 0:
            return None
        first_ok, _ = capture.read()
        capture.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
        last_ok, _ = capture.read()
        if not first_ok or not last_ok:
            return None
        return {'frames': count, 'fps': fps, 'width': width, 'height': height,
                'bytes': path.stat().st_size}
    finally:
        capture.release()


def output_path(root: Path, entry: dict) -> Path:
    rel = Path(entry['url'])
    if rel.is_absolute() or '..' in rel.parts or rel.suffix:
        raise ValueError(f'unsafe clip URL: {rel}')
    return root / f'{rel}.mp4'


def encode_one(entry: dict, args: argparse.Namespace) -> str:
    expected = int(entry['source_frames'])
    target = output_path(args.output_root, entry)
    if video_info(target, expected) is not None:
        return 'skipped'
    if shutil.disk_usage(args.output_root).free < args.min_free_gib * 1024 ** 3:
        raise RuntimeError(f'less than {args.min_free_gib} GiB free; stopping before disk fills')
    directory = args.input_root / entry['url']
    frames = frame_paths(directory, expected)
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f'{entry["url"]}: unreadable first JPEG')
    height, width = first.shape[:2]
    video_filter = 'pad=ceil(iw/2)*2:ceil(ih/2)*2'
    if width % 2 or height % 2:
        # Black padding bleeds into the last real pixel under yuv420p subsampling.
        # Smear two edge pixels after padding to keep the source border intact.
        video_filter += (f',fillborders=right={2 if width % 2 else 0}:'
                         f'bottom={2 if height % 2 else 0}:mode=smear')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f'{target.stem}.partial.rgb.{os.getpid()}.'
                            f'{threading.get_ident()}.mp4')
    command = [
        str(args.ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
        '-framerate', '4', '-start_number', '1', '-i', str(directory / '%08d.jpg'),
        '-frames:v', str(expected), '-an', '-c:v', 'libx264', '-preset', args.preset,
        '-crf', str(args.crf), '-pix_fmt', 'yuv420p',
        '-vf', video_filter, '-threads:v', str(args.threads),
        '-movflags', '+faststart', str(temp),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        if video_info(temp, expected) is None:
            raise RuntimeError(f'{entry["url"]}: encoded MP4 failed verification')
        os.replace(temp, target)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'{entry["url"]}: ffmpeg failed: {exc.stderr[-2000:]}') from exc
    finally:
        if temp.exists():
            temp.unlink()
    return 'encoded'


def write_manifest(entries: list[dict], args: argparse.Namespace) -> None:
    clips = []
    for entry in sorted(entries, key=lambda item: item['url']):
        info = video_info(output_path(args.output_root, entry), int(entry['source_frames']))
        if info is None:
            raise RuntimeError(f'incomplete output at final audit: {entry["url"]}')
        clips.append({'url': entry['url'], 'source_frames': entry['source_frames'],
                      'rgb_video': f'{entry["url"]}.mp4', **info})
    manifest = {
        'schema_version': 1,
        'source_frame_root': str(args.input_root),
        'depth_manifest': str(args.depth_manifest),
        'depth_manifest_sha256': sha256(args.depth_manifest),
        'rgb_video_root': str(args.output_root),
        'codec': 'h264/libx264', 'crf': args.crf, 'preset': args.preset,
        'fps': 4, 'pixel_format': 'yuv420p',
        'padding': 'pad odd dimensions to even with smeared edges; training metadata keeps source dimensions',
        'clips': clips,
    }
    temp = args.output_root / 'manifest.json.partial'
    with temp.open('w') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    os.replace(temp, args.output_root / 'manifest.json')
    print(f'verified {len(clips)} RGB MP4s; manifest={args.output_root / "manifest.json"}',
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_root', type=Path)
    parser.add_argument('output_root', type=Path)
    parser.add_argument('--depth-manifest', required=True, type=Path)
    parser.add_argument('--ffmpeg', type=Path,
                        default=Path(shutil.which('ffmpeg') or 'ffmpeg'))
    parser.add_argument('--crf', type=int, default=14)
    parser.add_argument('--preset', default='veryfast')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--min-free-gib', type=float, default=80)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--url', help='one exact clip URL for a pilot')
    args = parser.parse_args()
    check_media_roots(args.input_root, args.output_root)
    for key in ('input_root', 'output_root', 'depth_manifest', 'ffmpeg'):
        setattr(args, key, getattr(args, key).resolve())
    if not args.input_root.is_dir() or not args.depth_manifest.is_file() or not args.ffmpeg.is_file():
        raise FileNotFoundError('input root, depth manifest, or ffmpeg is missing')
    if not 0 <= args.crf <= 51 or args.workers < 1 or args.threads < 1 or args.min_free_gib < 0:
        raise ValueError('invalid CRF, worker count, thread count, or free-space limit')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if args.limit is not None and args.url is not None:
        raise ValueError('--limit and --url are mutually exclusive')
    with args.depth_manifest.open() as handle:
        depth = json.load(handle)
    entries = depth['clips']
    if len(entries) != 7873 or depth.get('fps') != 4:
        raise ValueError('expected the complete 7,873-clip 4-fps Exo depth manifest')
    if args.url is not None:
        entries = [entry for entry in entries if entry['url'] == args.url]
        if not entries:
            raise ValueError(f'URL not found in depth manifest: {args.url}')
    if args.limit is not None:
        entries = entries[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    pending = [entry for entry in entries
               if video_info(output_path(args.output_root, entry), int(entry['source_frames'])) is None]
    print(f'{len(entries)} clips, {sum(int(e["source_frames"]) for e in entries)} frames; '
          f'{len(pending)} pending; free={shutil.disk_usage(args.output_root).free / 1024 ** 3:.1f} GiB',
          flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(encode_one, entry, args): entry for entry in
                   sorted(pending, key=lambda item: item['source_frames'], reverse=True)}
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 25 == 0 or completed == len(pending):
                print(f'encoded {completed}/{len(pending)} pending clips', flush=True)
    write_manifest(entries, args)


if __name__ == '__main__':
    main()
