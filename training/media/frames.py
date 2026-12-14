"""Build the 4-fps training JPEGs from source clips, resize them or render gaze."""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from directories import check_media_roots

SOURCES = Path(__file__).resolve().parent / "sources"


def records(name):
    with (SOURCES / f"{name}.tsv").open() as source:
        return list(dict.fromkeys(row["clip"] for row in csv.DictReader(source, delimiter="\t")))


def extract(args, clip, out):
    if args.dataset == "ego":
        uid, start, end = clip.rsplit("_", 2)
        segment = ["-ss", str(float(start)), "-t", str(float(end) - float(start))]
        video = args.source / f"{uid}.mp4"
    else:
        segment = []
        video = args.source / f"{clip}.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *segment, "-i", video,
                    "-vf", "fps=4", "-qscale:v", "3", out / "%08d.jpg"], check=True)
    if not (out / "00000001.jpg").is_file():
        raise ValueError(f"Zero frames extracted from {clip}")


def transform(args, clip, out):
    import cv2
    frames = sorted((args.source / clip).glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No frames under {args.source / clip}")
    if args.operation == "foveate":
        import numpy as np
        from foveate import foveate
        coords = np.loadtxt(args.coords / (clip + ".csv"), delimiter=",", skiprows=1, ndmin=2)
        if coords.shape != (len(frames), 2) or not np.isfinite(coords).all():
            raise ValueError(f"Invalid gaze coordinates for {clip}")
    for i, frame in enumerate(frames):
        img = cv2.imread(str(frame))
        if img is None:
            raise ValueError(f"Could not read {frame}")
        if args.operation == "foveate":
            img = foveate(img, tuple(coords[i]), alpha=2.0, p=2.0)
        else:
            h, w = img.shape[:2]
            if max(w, h) <= 640:
                shutil.copyfile(frame, out / frame.name)
                continue
            scale = 640 / max(w, h)
            img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(out / frame.name), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write {out / frame.name}")


def process(args, clip):
    dest = args.output / clip
    if args.operation == "link-viscop":
        source = (args.source / clip).resolve(strict=True)
        if dest.is_file() and dest.samefile(source):
            return
        dest.symlink_to(source)
        return
    if dest.is_dir():
        if not (dest / "00000001.jpg").is_file():
            raise ValueError(f"Incomplete output {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".frames-") as tmp:
        prepared = Path(tmp) / "frames"
        prepared.mkdir()
        if args.operation == "extract":
            extract(args, clip, prepared)
        else:
            transform(args, clip, prepared)
        os.rename(prepared, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("extract", "resize", "foveate", "link-viscop"):
        p = commands.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("output", type=Path)
        if name == "foveate":
            p.add_argument("--coords", type=Path, required=True)
        if name in ("resize", "extract"):
            p.add_argument("--dataset", choices=("ego", "exo"), required=True)
        if name == "resize":
            p.add_argument("--exclude", type=Path, help="Skip these newline-delimited clip IDs")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--limit", type=int, help="Process the first N clips from the inventory")
    args = parser.parse_args()
    check_media_roots(args.source, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    clips = records("viscop" if args.operation == "link-viscop" else getattr(args, "dataset", "ego"))
    if getattr(args, "exclude", None):
        exclude = set(args.exclude.read_text().splitlines())
        clips = [clip for clip in clips if clip not in exclude]
    clips = clips[:args.limit]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(lambda clip: process(args, clip), clips), 1):
            if count % 100 == 0 or count == len(clips):
                print(f"{count} clips ready", flush=True)


if __name__ == "__main__":
    main()
