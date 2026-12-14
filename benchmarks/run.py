"""Run one benchmark and print its scores. PVQA judging is a separate step."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["mm-probench", "pvqa-ego", "pvqa-web", "ovo-timing", "streamgaze"])
    parser.add_argument("--data", type=Path, required=True, help="Benchmark directory")
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"),
                        help="Model directory (default: CHECKPOINT)")
    parser.add_argument("--output", type=Path, help="Prediction directory (default: runs/<benchmark>)")
    parser.add_argument("--model", choices=["blip-live-mod", "promm", "videochat3"], default="blip-live-mod")
    parser.add_argument("--fixed", help="Fixed input for ProMM or VideoChat3, e.g. rgb+depth")
    parser.add_argument("--judge", action="store_true", help="Grade existing PVQA predictions with GPT-4.1")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args()
    name = args.benchmark
    output = args.output or Path("runs") / name
    data = ["--data", args.data, "--output", output]

    def run(module, *arguments):
        command = [sys.executable, "-m", "benchmarks." + module, *arguments]
        print(shlex.join(map(str, command)), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)

    if args.judge:
        if not name.startswith("pvqa-"):
            parser.error("--judge applies only to saved PVQA predictions")
        if not args.dry_run and not (output / "predictions.tsv").is_file():
            parser.error(f"Generate predictions in {output} before judging")
        run("video", name, "judge", *data, "--judge-model", "gpt-4.1")
        run("score", name, output / "predictions_scores.json")
        return

    if args.checkpoint is None:
        parser.error("Set CHECKPOINT or pass --checkpoint")
    if args.fixed and args.model == "blip-live-mod":
        parser.error("--fixed requires --model promm or videochat3")
    model = ["--model", args.model, "--checkpoint", args.checkpoint]
    if args.fixed:
        model.extend(["--fixed", args.fixed])

    if name == "mm-probench":
        annotation = ["--annotation", args.data / "benchmark.jsonl"]
        run("mm_probench", "--media", args.data, *annotation, "--output", output, *model)
        run("score", name, output, *annotation)
    elif name == "streamgaze":
        run("streamgaze.run", *data, *model)
        run("score", name, output)
    else:
        run("video", name, "generate", *data, *model)
        run("video", name, "merge", *data)
        if name == "ovo-timing":
            run("score", name, output / "predictions.tsv")
        else:
            print("To grade these predictions with GPT-4.1, repeat the command with --judge.")


if __name__ == "__main__":
    main()
