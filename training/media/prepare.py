"""Build the BLIP-Live-MoD training media, or generate matching views for other videos."""
import argparse
import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path

from download import VISCOP_JSON, download, ego4d

HERE = Path(__file__).resolve().parent
STAGES = ("setup", "download", "annotations", "ego", "exo", "viscop")
DEPTH_SHA = "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"
GLC_SHA = "d247059823791ccc968dc106a3c9577ce0f1d3f9dd09a7f64056af5802eef840"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES, "videos"),
                        help="Run all training stages, one stage, or 'videos' for custom RGB videos.")
    parser.add_argument("--data-root", type=Path, default=os.getenv("DATA_ROOT"),
                        help="Storage for downloads, extractors and training media (default: DATA_ROOT).")
    parser.add_argument("--gpus", type=int, default=1, help="Number of visible GPUs to use (default: 1).")
    parser.add_argument("--ego4d-manifest", type=Path, default=os.getenv("EGO4D_MANIFEST"),
                        help="Ego4D v2 clips/manifest.csv (default: EGO4D_MANIFEST).")
    parser.add_argument("--glc-checkpoint", type=Path, default=os.getenv("GLC_CHECKPOINT"),
                        help="Ego4D GLC weights (default: GLC_CHECKPOINT or upstream/GLC/checkpoints/ego4d_glc.pyth).")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing files.")
    custom = parser.add_argument_group("videos")
    custom.add_argument("--rgb", type=Path, help="Input video directory.")
    custom.add_argument("--depth", type=Path, help="Output directory for depth.")
    custom.add_argument("--gaze", type=Path, help="Output directory for foveated RGB.")
    args = parser.parse_args()
    if not args.data_root:
        parser.error("Set DATA_ROOT or pass --data-root.")
    if args.gpus < 1:
        parser.error("--gpus must be positive.")
    if args.stage == "videos":
        if not args.rgb or not (args.depth or args.gaze):
            parser.error("videos requires --rgb and at least one of --depth or --gaze.")
        if args.depth and args.gaze and args.depth.resolve() == args.gaze.resolve():
            parser.error("Use separate output directories for depth and gaze.")
    elif args.rgb or args.depth or args.gaze:
        parser.error("--rgb, --depth and --gaze are only for the videos stage.")
    return args


def checkout(repo, revision, dest):
    if not dest.exists():
        subprocess.run(["git", "clone", f"https://github.com/{repo}.git", dest], check=True)
        subprocess.run(["git", "-C", dest, "checkout", "--detach", revision], check=True)
    actual = subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise SystemExit(f"Expected {dest} at revision {revision}. Found {actual}.")


def setup(da, glc, weights):
    checkout("DepthAnything/Depth-Anything-V2", "cb288899bb0e940151a8e70744f05280fc696505", da)
    checkout("BolinLai/GLC", "0025371daf4fe48f3c5e9a2da2d1f17292eb5228", glc)
    # GLC imports a detection layer even when only running gaze estimation.
    apply = ["git", "-C", glc, "apply"]
    patch = HERE / "glc-optional-roi.patch"
    if subprocess.run([*apply, "--reverse", "--check", patch], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*apply, patch], check=True)
    (glc / "checkpoints").mkdir(exist_ok=True)
    if not weights.is_file():
        from huggingface_hub import hf_hub_download
        hf_hub_download("depth-anything/Depth-Anything-V2-Large", weights.name, local_dir=weights.parent)


def verify(path, expected):
    if not path.is_file():
        if expected == GLC_SHA:
            raise SystemExit("Set GLC_CHECKPOINT to the downloaded Ego4D GLC weights.")
        raise SystemExit(f"Missing {path}. Run the setup stage first.")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}.")


def main():
    args = parse_args()
    stages = STAGES if args.stage == "all" else [args.stage]
    root = args.data_root.expanduser().resolve()
    src, tmp = root / "upstream", root / "intermediate"
    frames, videos = root / "train_frames", root / "train_videos"
    da, glc = src / "Depth-Anything-V2", src / "GLC"
    depth = da / "checkpoints/depth_anything_v2_vitl.pth"
    gaze = args.glc_checkpoint or glc / "checkpoints/ego4d_glc.pyth"
    if not args.dry_run:
        tmp.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(tmp)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(da), str(glc), os.getenv("PYTHONPATH"))))

    def run(script, *params, gpu=False):
        launch = []
        if gpu and args.gpus > 1:
            launch = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}"]
        cmd = [sys.executable, *launch, str(HERE / script), *map(str, params)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    if "setup" in stages:
        print(f"Set up Depth Anything V2 and GLC under {src}", flush=True)
        if not args.dry_run:
            setup(da, glc, depth)
    if not args.dry_run:
        if args.stage in ("all", "setup", "ego", "exo", "viscop") or args.depth:
            verify(depth, DEPTH_SHA)
        if args.stage in ("all", "ego", "viscop") or args.gaze or (
                args.stage == "setup" and (args.glc_checkpoint or gaze.is_file())):
            verify(gaze, GLC_SHA)

    if "download" in stages:
        print(f"Download Ego4D, OL617K, ViSCoP and LLaVA-Video to {src}", flush=True)
        if not args.dry_run:
            ego4d(src / "ego4d_clips", args.ego4d_manifest)
            download(src)
    if "annotations" in stages:
        run("prepare_annotations.py", "--ol617k", src / "ol617k",
            "--viscop", src / "viscop" / VISCOP_JSON, "--output", root / "source")

    glc_args = ["--cfg", glc / "configs/Ego4d/MVIT_B_16x4_CONV.yaml", "--ckpt", gaze]
    if "ego" in stages:
        rgb = tmp / "ego_rgb"
        run("frames.py", "extract", src / "ego4d_clips", rgb, "--dataset", "ego")
        run("gaze_frames.py", rgb, tmp / "ego_coords", *glc_args, gpu=True)
        run("frames.py", "foveate", rgb, tmp / "ego_gaze", "--coords", tmp / "ego_coords")
        run("frames.py", "resize", tmp / "ego_gaze", frames / "ego_timeqa_foveated", "--dataset", "ego")
        run("frames.py", "resize", rgb, frames / "ego_timeqa", "--dataset", "ego")

        # The original run used resized RGB for 393 intervals and native RGB otherwise.
        resized = HERE / "sources/ego-depth-640.txt"
        run("depth_frames.py", rgb, tmp / "ego_depth", "--checkpoint", depth,
            "--exclude", resized, "--io-threads", 10, gpu=True)
        run("frames.py", "resize", tmp / "ego_depth", frames / "ego_timeqa_depth",
            "--dataset", "ego", "--exclude", resized)
        run("depth_frames.py", frames / "ego_timeqa", frames / "ego_timeqa_depth", "--checkpoint", depth,
            "--include", resized, "--max-side", 640, "--io-threads", 10, gpu=True)

    if "exo" in stages:
        run("frames.py", "extract", src / "llava", tmp / "exo_rgb", "--dataset", "exo")
        run("frames.py", "resize", tmp / "exo_rgb", frames / "llava", "--dataset", "exo")
        run("depth_exo.py", frames / "llava", videos / "llava_depth_4fps",
            "--annotation", root / "source/llava_exo_sample.jsonl", "--checkpoint", depth, gpu=True)
        run("rgb_exo.py", frames / "llava", videos / "llava_rgb_4fps",
            "--depth-manifest", videos / "llava_depth_4fps/manifest.json")

    if "viscop" in stages:
        vs = root / "VisCoP_Data"
        run("frames.py", "link-viscop", src / "viscop/egocentric_videos", vs / "egocentric_videos")
        run("depth_video.py", vs / "egocentric_videos", vs / "depth_egocentric_videos",
            "--checkpoint", depth, gpu=True)
        run("gaze_video.py", vs / "egocentric_videos", vs / "egocentric_foveated_videos", *glc_args, gpu=True)

    if "videos" in stages:
        if args.depth:
            run("depth_video.py", args.rgb, args.depth, "--checkpoint", depth, gpu=True)
        if args.gaze:
            run("gaze_video.py", args.rgb, args.gaze, *glc_args, gpu=True)


if __name__ == "__main__":
    main()
