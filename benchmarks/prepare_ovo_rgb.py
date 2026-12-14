"""Create paired 4-fps RGB copies for the 172 OVO-Timing evaluation clips.

Frame k samples source frame floor((k / 4) * source_fps), clamped at EOF,
matching OVOTiming.save_forward_stream_frames, including its final timestamp.
Six supplied depth clips end one frame earlier and require EOF clamping there.
Original RGB/depth videos are never modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading

import cv2
import decord
import numpy as np


def download_sources(root: Path) -> None:
    """Download the cumulative chunks and VideoChat3 timing annotations."""
    from huggingface_hub import hf_hub_download

    hf_hub_download("ZZQ987/VideoChat3_Eval_Online_Json", "ovobench/ovobench_timing.json",
                    repo_type="dataset", revision="a9354a4dc77966ae19060dfc876b91967e209d35",
                    local_dir=root / "anno_src")
    archive = hf_hub_download("TianyiShe/OVO-Bench_data_chunked_videos", "chunked_videos.tar.gz",
                              repo_type="dataset", revision="a7674c87777be4d02677f9cb67dfc876eaa11777",
                              local_dir=root)
    subprocess.run(["tar", "--skip-old-files", "-xf", archive, "-C", root], check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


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


def evaluation_clips(args: argparse.Namespace) -> list[dict]:
    records = json.loads(args.annotation.read_text())
    records = [r for r in records if r.get('task') in ('CRR', 'REC', 'SSR')]
    if Counter(r['task'] for r in records) != {'CRR': 48, 'REC': 82, 'SSR': 42}:
        raise ValueError('expected the complete 172-sample OVO-Timing annotation')
    clips = []
    seen = set()
    for record in records:
        sid = int(record['id'])
        if sid in seen:
            raise ValueError(f'duplicate sample id: {sid}')
        seen.add(sid)
        # The stock dataset resolves the largest numbered cumulative chunk.
        chunks = [p for p in args.input_root.glob(f'{sid}_*.mp4')
                  if p.stem.rsplit('_', 1)[1].isdigit()]
        source = max(chunks, key=lambda p: int(p.stem.rsplit('_', 1)[1])) if chunks else args.input_root / f'{sid}.mp4'
        depth = args.depth_root / source.name
        if not source.is_file() or (not args.rgb_only and not depth.is_file()):
            raise FileNotFoundError(f'missing RGB/depth pair for sample {sid}: {source.name}')
        end = float(record['test_info'][-1]['realtime'])
        start = float(record['ask_time']) if record['task'] == 'CRR' else 0.0
        if any(abs(t * 4 - round(t * 4)) > 1e-6 for t in (start, end)):
            raise ValueError(f'{sid}: annotation times do not lie on the 4-fps grid')
        frames = round(end * 4) + 1
        clips.append({'sample_id': sid, 'task': record['task'], 'filename': source.name,
                      'end_time': end, 'frames': frames})
    return sorted(clips, key=lambda c: c['sample_id'])


def check_quality(target: Path, source: decord.VideoReader,
                  indices: list[int], width: int, height: int) -> dict:
    """Compare first/middle/final encoded frames to the exact selected RGB frames."""
    capture = cv2.VideoCapture(str(target))
    psnrs = []
    try:
        for k in sorted({0, len(indices) // 2, len(indices) - 1}):
            capture.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f'{target}: cannot decode frame {k}')
            rgb = cv2.cvtColor(bgr[:height, :width], cv2.COLOR_BGR2RGB)
            original = source[indices[k]].asnumpy()
            error = np.mean((rgb.astype(np.float32) - original.astype(np.float32)) ** 2)
            psnr = 100.0 if error == 0 else 10 * math.log10(255 ** 2 / float(error))
            if psnr < 30:
                raise ValueError(f'{target}: frame {k} PSNR={psnr:.2f} dB; sampling/quality check failed')
            psnrs.append(psnr)
    finally:
        capture.release()
    return {'quality_check_frames': len(psnrs), 'min_psnr_db': min(psnrs),
            'mean_psnr_db': sum(psnrs) / len(psnrs)}


def encode_one(clip: dict, args: argparse.Namespace) -> dict:
    name, count = clip['filename'], clip['frames']
    source_path = args.input_root / name
    depth_path = args.depth_root / name
    target = args.output_root / name
    depth_info = None
    if not args.rgb_only:
        depth_info = video_info(depth_path, count) or video_info(depth_path, count - 1)
        if depth_info is None:
            raise ValueError(f'{depth_path}: expected {count} or {count - 1} readable frames at 4 fps')
    reader = decord.VideoReader(str(source_path), ctx=decord.cpu(0), num_threads=1)
    fps = float(reader.get_avg_fps())
    if fps <= 0 or len(reader) < 1:
        raise ValueError(f'{source_path}: invalid RGB source metadata')
    first = reader[0].asnumpy()
    height, width = first.shape[:2]
    if depth_info and (abs(width - depth_info['width']) > 1 or abs(height - depth_info['height']) > 1):
        raise ValueError(f'{name}: source RGB and depth dimensions disagree')
    indices = [min(int((k / 4) * fps), len(reader) - 1) for k in range(count)]
    status = 'verified_existing'
    if not target.exists():
        if args.audit_only:
            raise FileNotFoundError(target)
        if shutil.disk_usage(args.output_root).free < args.min_free_gib * 1024 ** 3:
            raise RuntimeError(f'less than {args.min_free_gib} GiB free; stopping')
        temp = target.with_name(f'.{target.stem}.partial.{os.getpid()}.{threading.get_ident()}.mp4')
        video_filter = 'pad=ceil(iw/2)*2:ceil(ih/2)*2'
        if width % 2 or height % 2:
            video_filter += (f',fillborders=right={2 if width % 2 else 0}:'
                             f'bottom={2 if height % 2 else 0}:mode=smear')
        command = [str(args.ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                   '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
                   '-framerate', '4', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                   '-preset', args.preset, '-crf', str(args.crf), '-pix_fmt', 'yuv420p',
                   '-vf', video_filter, '-threads:v', str(args.threads),
                   '-movflags', '+faststart', str(temp)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert process.stdin is not None
            # Bound RAM independently of clip length and source resolution.
            for offset in range(0, count, 16):
                batch = reader.get_batch(indices[offset:offset + 16]).asnumpy()
                process.stdin.write(batch.tobytes())
            process.stdin.close()
            assert process.stderr is not None
            error_text = process.stderr.read().decode(errors='replace')
            if process.wait() != 0:
                raise RuntimeError(f'{name}: ffmpeg failed: {error_text[-2000:]}')
            if video_info(temp, count) is None:
                raise ValueError(f'{name}: output metadata/decode verification failed')
            quality = check_quality(temp, reader, indices, width, height)
            # Publish atomically without overwriting a concurrent/existing output.
            os.link(temp, target)
            status = 'encoded'
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            if process.stdin is not None:
                process.stdin.close()
            if process.stderr is not None:
                process.stderr.close()
            if temp.exists():
                temp.unlink()
    else:
        quality = check_quality(target, reader, indices, width, height)
    info = video_info(target, count)
    if info is None or info['width'] != width + width % 2 or info['height'] != height + height % 2:
        raise ValueError(f'{target}: invalid existing/output metadata; refusing to overwrite')
    depth_meta = {}
    if depth_info:
        depth_meta = dict(depth_bytes=depth_path.stat().st_size, depth_frames=depth_info['frames'],
                          depth_endpoint_clamped=depth_info['frames'] != count,
                          depth_width=depth_info['width'], depth_height=depth_info['height'])
    return {**clip, **info, **quality, **depth_meta, 'status': status, 'source_fps': fps,
            'source_frames': len(reader), 'source_width': width, 'source_height': height,
            'source_bytes': source_path.stat().st_size,
            'first_source_index': indices[0], 'last_source_index': indices[-1],
            'source_indices_sha256': hashlib.sha256(json.dumps(indices).encode()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='OVO-Bench dataset directory')
    parser.add_argument('--download', action='store_true', help='Fetch pinned source chunks and timing annotations')
    parser.add_argument('--annotation', type=Path, help='Defaults to anno_src/ovobench/ovobench_timing.json')
    parser.add_argument('--output-root', type=Path, help='Defaults to rgb_chunked_videos_4fps/ inside --data')
    parser.add_argument('--ffmpeg', default='ffmpeg', help='FFmpeg executable with libx264 support')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--crf', type=int, default=14)
    parser.add_argument('--preset', default='veryfast')
    parser.add_argument('--min-free-gib', type=float, default=0)
    parser.add_argument('--limit', type=int, help='pilot: process only this many clips; do not publish the full manifest')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--rgb-only', action='store_true', help='Prepare RGB without reference depth streams')
    args = parser.parse_args()
    if (args.workers < 1 or args.threads < 1 or not 0 <= args.crf <= 51
            or args.min_free_gib < 0 or args.limit is not None and args.limit < 1):
        raise ValueError('invalid worker, encoding, or disk-space settings')
    args.input_root = (args.data / 'chunked_videos').resolve()
    args.depth_root = (args.data / 'depth_chunked_videos_4fps').resolve()
    args.annotation = (args.annotation or args.data / 'anno_src/ovobench/ovobench_timing.json').resolve()
    args.output_root = (args.output_root or args.data / 'rgb_chunked_videos_4fps').resolve()
    if not args.audit_only and not shutil.which(args.ffmpeg):
        parser.error('Install FFmpeg with libx264 or pass --ffmpeg PATH')
    if args.output_root in (args.input_root, args.depth_root):
        raise ValueError('output root must be separate from original RGB/depth media')
    if args.download:
        download_sources(args.data)
    cv2.setNumThreads(1)
    clips = evaluation_clips(args)
    if args.limit is not None:
        clips = clips[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f'{len(clips)} clips; {sum(c["frames"] for c in clips)} output frames; '
          f'workers={args.workers}; output={args.output_root}', flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(encode_one, clip, args): clip for clip in clips}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f'{len(results)}/{len(clips)} {result["filename"]}: {result["status"]}; '
                  f'{result["frames"]} frames; min PSNR={result["min_psnr_db"]:.2f} dB', flush=True)
    if args.limit is not None:
        print('pilot passed; full manifest not published', flush=True)
        return
    manifest = {'schema_version': 1, 'benchmark': 'OVO-Timing',
                'annotation': str(args.annotation), 'annotation_sha256': sha256(args.annotation),
                'source_rgb_root': str(args.input_root), 'depth_root': None if args.rgb_only else str(args.depth_root),
                'rgb_root': str(args.output_root), 'fps': 4, 'codec': 'h264/libx264',
                'crf': args.crf, 'preset': args.preset, 'pixel_format': 'yuv420p',
                'sampling': 'source_index=min(floor((k/4)*decord_avg_fps),source_frames-1)',
                'endpoint': 'inclusive k=0..round(annotation_end_time*4)',
                'clips': sorted(results, key=lambda c: c['sample_id'])}
    temp = args.output_root / f'.manifest.{os.getpid()}.partial.json'
    with temp.open('x') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    os.replace(temp, args.output_root / 'manifest.json')
    print(f'OVO_RGB_4FPS_READY {len(results)} clips; {sum(r["frames"] for r in results)} frames; '
          f'{sum(r["bytes"] for r in results) / 1024**3:.2f} GiB; manifest={args.output_root / "manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
