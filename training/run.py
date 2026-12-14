"""Prepare data, train ProMM, score its answers, or train BLIP-Live-MoD."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
REVISION = "37fa901ec5913f84bc31108ebc1e60ad1903634c"
RUNS = {"promm": "promm", "selector": "blip-live-mod"}


class Recipe:
    def __init__(self, args):
        self.root = args.data_root.expanduser().resolve()
        self.prep = self.root / "prepared"
        self.base = self.root / "base-promm"
        self.runs = self.root / "runs"
        self.dry_run = args.dry_run
        self.gpus = args.gpus

    def run(self, *command, output=None):
        # Annotation writers publish complete files atomically. Reuse them on restart.
        if output and output.exists():
            print(f"Reusing {output}")
            return
        print(shlex.join(map(str, command)), flush=True)
        if not self.dry_run:
            subprocess.run(command, cwd=HERE.parent, check=True)

    def convert(self, module, output, *args):
        self.run(sys.executable, "-m", f"training.{module}", *args, "--out", output, output=output)

    def prepare(self):
        source = self.root / "source"
        snapshot = self.root / "videochat3-4b"
        if not self.dry_run:
            for filename in ("viscop_combined.jsonl", "ego_timeqa.jsonl", "llava_exo_sample.jsonl"):
                if not (source / filename).is_file():
                    raise SystemExit(f"Missing {source / filename}. Follow docs/training-media.md first.")
        for manifest in sorted((HERE / "manifests").glob("*.json")):
            dest = self.root / manifest.name
            if dest.exists() and dest.read_bytes() != manifest.read_bytes():
                raise SystemExit(f"Existing manifest differs from {manifest}: {dest}")
            self.run("cp", manifest, dest, output=dest)
        if not self.base.exists():
            self.run("hf", "download", "MCG-NJU/VideoChat3-4B", "--revision", REVISION,
                     "--local-dir", snapshot)
            self.run(sys.executable, "training/prepare_base.py", snapshot, self.base)
        self.convert("data.prepare_viscop", self.prep / "viscop.jsonl",
                     "--src", source / "viscop_combined.jsonl", "--media-root", self.root)
        for split, filename in (("ego", "ego_timeqa.jsonl"), ("exo", "llava_exo_sample.jsonl")):
            self.convert("data.prepare_proactive", self.prep / f"{split}-promm.jsonl",
                         "--src", source / filename)

    def score(self, module, teacher, source, directory, *args):
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible else []
        workers = []
        try:
            for shard in range(self.gpus):
                gpu = devices[shard] if shard < len(devices) else str(shard)
                # The Ego scorer takes an output directory, Exo takes a filename.
                out = directory if module == "extract_labels" else directory / f"labels_shard{shard:02d}.jsonl"
                command = [sys.executable, "-m", f"training.labels.{module}", "--model", teacher,
                           "--src", source, *args, "--out", out, "--shard", str(shard), "--nshards", str(self.gpus)]
                print(f"CUDA_VISIBLE_DEVICES={gpu}", shlex.join(map(str, command)), flush=True)
                if not self.dry_run:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                    workers.append(subprocess.Popen(command, env=env, cwd=HERE.parent))
            while workers:
                for worker in workers.copy():
                    if worker.poll() is None:
                        continue
                    if worker.returncode:
                        raise SystemExit(f"Scoring failed: {worker.args}")
                    workers.remove(worker)
                if workers:
                    time.sleep(1)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()

    def labels(self, teacher):
        teacher = (teacher or self.runs / "promm/final").expanduser().resolve()
        scores = self.root / "teacher-scores"
        frames = self.root / "train_frames"
        videos = self.root / "train_videos"
        depth = videos / "llava_depth_4fps"
        ego, exo = self.prep / "ego-promm.jsonl", self.prep / "exo-holds.jsonl"
        if not self.dry_run:
            if not (teacher / "model.safetensors.index.json").is_file():
                raise SystemExit("Finish the promm stage first or pass --teacher /path/to/completed/export")
            for path in (ego, self.prep / "exo-promm.jsonl", depth / "manifest.json",
                         videos / "llava_rgb_4fps/manifest.json", frames / "llava", frames / "ego_timeqa",
                         frames / "ego_timeqa_depth", frames / "ego_timeqa_foveated"):
                if not path.exists():
                    raise SystemExit(f"Missing training input: {path}")
            # Resuming a shard with another teacher or shard count would mix scores.
            config = scores / "settings.json"
            settings = {"teacher": str(teacher), "shards": self.gpus}
            if any(scores.glob("*/*.jsonl")) or any(scores.glob("*.jsonl")):
                if not config.exists() or json.loads(config.read_text()) != settings:
                    raise SystemExit(f"Resume with the original teacher and GPU count. See {config}")
            else:
                for split in ("ego", "exo"):
                    if (self.prep / f"{split}-selector.jsonl").exists():
                        raise SystemExit(f"Found selector targets without teacher scores in {self.prep}")
                scores.mkdir(exist_ok=True)
                config.write_text(json.dumps(settings, indent=2) + "\n")

        self.convert("data.exo_holds", exo, "--src", self.prep / "exo-promm.jsonl")
        ego_labels, exo_labels = scores / "ego.jsonl", scores / "exo.jsonl"
        if not ego_labels.exists():
            self.score("extract_labels", teacher, ego, scores / "ego", "--frames", frames)
            if not self.dry_run:
                temp = scores / "ego.jsonl.tmp"
                with temp.open("wb") as output:
                    for shard in range(self.gpus):
                        with (scores / f"ego/labels_shard{shard:02d}.jsonl").open("rb") as part:
                            shutil.copyfileobj(part, output)
                temp.rename(ego_labels)
        if not exo_labels.exists():
            self.score("exo_three_choice_labels", teacher, exo, scores / "exo", "--rgb-root", frames / "llava",
                       "--depth-root", depth, "--depth-manifest", depth / "manifest.json")
            self.convert("labels.merge_exo_three_choice_labels", exo_labels, "--src", exo,
                         "--depth-manifest", depth / "manifest.json", "--shards", scores / "exo",
                         "--nshards", str(self.gpus))
        self.convert("labels.convert_ego_to_modsel", self.prep / "ego-selector.jsonl",
                     "--src", ego, "--labels", ego_labels, "--hold-rate", ".027",
                     "--non-rgb-hold-rate", ".108", "--seed", "0")
        self.convert("labels.build_exo_video_modsel", self.prep / "exo-selector.jsonl",
                     "--src", exo, "--labels", exo_labels, "--rgb-manifest", videos / "llava_rgb_4fps/manifest.json",
                     "--depth-manifest", depth / "manifest.json", "--min-choice-margin", ".003",
                     "--rgb-hold-rate", ".027", "--non-rgb-hold-rate", ".108", "--seed", "0")

    def train(self, stage, steps):
        name = RUNS[stage]
        output = self.runs / (f"{name}-check-{steps}" if steps else name)
        self.run(sys.executable, "training/train.py", stage,
                 "--base", self.base, "--manifest", self.root / f"{name}.json", "--output", output,
                 "--gpus", str(self.gpus), *(["--steps", str(steps)] if steps else []))
        if not self.dry_run:
            exports = list(output.glob("*/hf-latest"))
            if len(exports) != 1 or not (exports[0] / "model.safetensors.index.json").is_file():
                raise SystemExit(f"Expected one complete export under {output}")
            final = output / "final"
            final.symlink_to(exports[0].resolve().relative_to(output))
            print(f"Checkpoint: {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "promm", "labels", "selector"])
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                        help="Training data directory (default: DATA_ROOT)")
    parser.add_argument("--gpus", type=int, help="GPUs on one node (default: 8 for training, 1 for labels)")
    parser.add_argument("--teacher", type=Path, help="Completed ProMM export for labels (default: runs/promm/final)")
    parser.add_argument("--steps", type=int, help="Limit training steps and save the check in a separate run")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without launching or writing files")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set DATA_ROOT or pass --data-root")
    if args.teacher and args.stage != "labels":
        parser.error("--teacher applies only to labels")
    if args.steps is not None and (args.stage not in RUNS or args.steps < 1):
        parser.error("--steps requires a training stage and a positive number of steps")
    if args.gpus is not None and (args.stage == "prepare" or args.gpus < 1):
        parser.error("--gpus requires a training or labels stage and a positive GPU count")
    args.gpus = args.gpus or (1 if args.stage == "labels" else 8)
    if args.stage in RUNS and 16 % args.gpus:
        parser.error("training GPU count must divide the global batch size of 16")
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if args.stage == "labels" and not args.dry_run and visible is not None:
        if len(visible.split(",")) < args.gpus or visible in ("", "-1"):
            parser.error(f"requested {args.gpus} GPUs but CUDA_VISIBLE_DEVICES={visible!r}")
    recipe = Recipe(args)
    if args.stage == "prepare":
        recipe.prepare()
    elif args.stage == "labels":
        recipe.labels(args.teacher)
    else:
        recipe.train(args.stage, args.steps)


if __name__ == "__main__":
    main()
