"""Shard a StreamGaze proactive task across GPUs, run eval.py per shard, merge.

Entries are split by estimated streamed seconds. The optional persistent work
directory turns each shard output into a restart point: completed checkpoints
are fed back to the benchmark, whose existing ``response`` guard skips them.
Without ``--work_dir`` the historical temporary-directory behaviour is kept.
"""
import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


_RESUME_ENV_KEYS = (
    "STREAMGAZE_MODEL_PATH",
    "STREAMGAZE_FPS",
    "STREAMGAZE_MAX_ROUNDS",
    "STREAMGAZE_MAX_TOKENS",
    "STREAMGAZE_TEMPERATURE",
    "STREAMGAZE_TOP_P",
    "STREAMGAZE_TOP_K",
    "STREAMGAZE_STANDBY_HIGH_RES_FRAMES",
    "STREAMGAZE_WARMUP_FRAMES",
    "STREAMGAZE_POLICY_PREROLL_SECONDS",
    "STREAMGAZE_READOUT_MAX_TOKENS",
    "STREAMGAZE_READOUT_PROMPT_ID",
    "STREAMGAZE_READOUT_SYSTEM_PROMPT",
    "STREAMGAZE_FIXED_MODALITY",
)


def _sec(ts):
    """Parse 'HH:MM:SS' / 'MM:SS' / seconds -> int seconds (0 on failure)."""
    parts = str(ts).split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return int(float(parts[0]))
    except Exception:
        return 0


def _entry_cost(entry, reuse_prefixes=False):
    """Cost proxy for independent prefixes or the hybrid warm-start protocol."""
    cost = 0
    for question in entry.get("questions", []):
        checkpoints = [
            _sec(test.get("realtime", 0)) or 1
            for test in question.get("test_info", [])
        ]
        if not reuse_prefixes:
            cost += sum(checkpoints)
            continue
        if not checkpoints:
            cost += 1
            continue
        fps = float(os.environ.get("STREAMGAZE_FPS", "1.0"))
        preroll = float(os.environ.get("STREAMGAZE_POLICY_PREROLL_SECONDS", "10"))
        warmup_cap = int(os.environ.get("STREAMGAZE_WARMUP_FRAMES", "32"))
        first, last = min(checkpoints), max(checkpoints)
        policy_start = max(0, int((first - preroll) * fps))
        final_round = max(1, int(last * fps))
        # A batched prefix still encodes every sampled image, followed by one
        # generation per full-rate policy round.
        cost += min(policy_start, warmup_cap) + max(0, final_round - policy_start)
    return max(cost, 1)


def _atomic_json_dump(data, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary, "w") as output:
            json.dump(data, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry_identity(entry):
    """Fields that establish that an old shard output has the same layout."""
    return (
        entry.get("video_path"),
        tuple(
            (
                question.get("question"),
                tuple(
                    (test.get("realtime"), test.get("type"))
                    for test in question.get("test_info", [])
                ),
            )
            for question in entry.get("questions", [])
        ),
    )


def _load_resume_output(path, expected):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as source:
            resumed = json.load(source)
    except Exception as exc:
        raise RuntimeError(f"invalid persistent shard output {path}: {exc}") from exc
    if len(resumed) != len(expected) or any(
        _entry_identity(old) != _entry_identity(new)
        for old, new in zip(resumed, expected)
    ):
        raise RuntimeError(f"persistent shard layout does not match current input: {path}")
    return resumed


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.streamgaze_metrics import accuracy_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--video_root", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument(
        "--workers_per_gpu",
        type=int,
        default=1,
        help="independent model workers per listed GPU (default: 1)",
    )
    parser.add_argument(
        "--work_dir",
        default=None,
        help="persistent shard/checkpoint directory; rerunning resumes completed checkpoints",
    )
    parser.add_argument("--use_gaze_instruction", action="store_true")
    parser.add_argument("--gaze_viz_video_root", default=None)
    parser.add_argument("--foveated_video_root", default=None)
    parser.add_argument(
        "--trace_dir", default=None, help="write one modality trace JSONL per worker"
    )
    parser.add_argument("--model_name", default="SelectorReadout")
    parser.add_argument(
        "--benchmark_name", default="StreamingBenchRemind_StreamGaze"
    )
    args = parser.parse_args()

    physical_gpus = [gpu for gpu in args.gpus.split(",") if gpu != ""]
    if not physical_gpus:
        raise ValueError("--gpus must contain at least one GPU")
    if args.workers_per_gpu < 1:
        raise ValueError("--workers_per_gpu must be >= 1")
    # Match the proven PVQA layout: shard % num_gpus chooses its GPU.
    worker_gpus = physical_gpus * args.workers_per_gpu
    worker_count = len(worker_gpus)
    with open(args.data_file) as source:
        data = json.load(source)
    reuse_prefixes = args.model_name in {
        "StreamingPolicy",
        "SelectorReadout",
        "FixedReadout",
    }

    shard_items = [[] for _ in range(worker_count)]
    shard_cost = [0] * worker_count
    heap = [(0, worker) for worker in range(worker_count)]
    heapq.heapify(heap)
    for index in sorted(
        range(len(data)),
        key=lambda item: _entry_cost(data[item], reuse_prefixes),
        reverse=True,
    ):
        load, worker = heapq.heappop(heap)
        cost = _entry_cost(data[index], reuse_prefixes)
        shard_items[worker].append((index, data[index]))
        shard_cost[worker] += cost
        heapq.heappush(heap, (load + cost, worker))

    repo_src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "src"
    )
    persistent = bool(args.work_dir)
    work_dir = (
        os.path.abspath(args.work_dir)
        if persistent
        else tempfile.mkdtemp(prefix="streamgaze_")
    )
    os.makedirs(work_dir, exist_ok=True)

    resume_environment = {key: os.environ.get(key) for key in _RESUME_ENV_KEYS}
    if args.model_name in {"SelectorReadout", "FixedReadout"}:
        sys.path.insert(0, repo_src)
        from model.readout_prompt import resolve_readout_prompt

        prompt_id, prompt_text = resolve_readout_prompt()
        # Pin effective defaults too, rather than two absent environment values.
        resume_environment.update(STREAMGAZE_READOUT_PROMPT_ID=prompt_id,
                                  STREAMGAZE_READOUT_SYSTEM_PROMPT=prompt_text)

    manifest = {
        "version": 1,
        "data_file": os.path.abspath(args.data_file),
        "data_sha256": _sha256(args.data_file),
        "video_root": os.path.abspath(args.video_root),
        "foveated_video_root": (
            os.path.abspath(args.foveated_video_root)
            if args.foveated_video_root
            else None
        ),
        "model_name": args.model_name,
        "benchmark_name": args.benchmark_name,
        "use_gaze_instruction": args.use_gaze_instruction,
        "physical_gpus": physical_gpus,
        "workers_per_gpu": args.workers_per_gpu,
        "worker_gpus": worker_gpus,
        "environment": resume_environment,
    }
    manifest_path = os.path.join(work_dir, "manifest.json")
    if persistent and os.path.exists(manifest_path):
        with open(manifest_path) as source:
            previous = json.load(source)
        if previous != manifest:
            raise RuntimeError(
                f"resume manifest mismatch in {work_dir}; use a fresh --work_dir"
            )
        print(f"[resume] validated persistent work directory {work_dir}", flush=True)
    else:
        _atomic_json_dump(manifest, manifest_path)

    processes = {}
    log_handles = {}
    shard_outputs = []
    done_markers = []
    for worker in range(worker_count):
        shard_file = os.path.join(work_dir, f"shard_{worker:02d}.json")
        shard_output = os.path.join(work_dir, f"shard_{worker:02d}_out.json")
        done_marker = os.path.join(work_dir, f"shard_{worker:02d}.done.json")
        expected = [entry for _, entry in shard_items[worker]]
        resumed = _load_resume_output(shard_output, expected) if persistent else None
        shard_data = resumed if resumed is not None else expected
        _atomic_json_dump(shard_data, shard_file)
        shard_outputs.append(shard_output)
        done_markers.append(done_marker)

        if persistent and os.path.exists(done_marker):
            if _load_resume_output(shard_output, expected) is None:
                raise RuntimeError(f"done marker without shard output: {done_marker}")
            print(
                f"[resume shard {worker:02d}] already complete on GPU "
                f"{worker_gpus[worker]}",
                flush=True,
            )
            continue

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = worker_gpus[worker]
        env["PYTHONPATH"] = repo_src + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        env["PYTHONUNBUFFERED"] = "1"
        if reuse_prefixes:
            threads = env.get("STREAMGAZE_TORCH_THREADS", "3")
            env["TORCH_THREADS"] = threads
            env["OMP_NUM_THREADS"] = threads
            env["MKL_NUM_THREADS"] = threads
            env["OPENBLAS_NUM_THREADS"] = threads
            env["NUMEXPR_NUM_THREADS"] = threads
            env["TOKENIZERS_PARALLELISM"] = "false"
            env.setdefault("STREAMGAZE_DECORD_THREADS", "1")

        command = [
            sys.executable,
            os.path.join(repo_src, "eval.py"),
            "--model_name",
            args.model_name,
            "--benchmark_name",
            args.benchmark_name,
            "--data_file",
            shard_file,
            "--output_file",
            shard_output,
            "--video_root",
            args.video_root,
        ]
        if args.use_gaze_instruction:
            command += ["--use_gaze_instruction"]
            if args.gaze_viz_video_root:
                command += ["--gaze_viz_video_root", args.gaze_viz_video_root]
        if args.foveated_video_root:
            command += ["--foveated_video_root", args.foveated_video_root]
        if args.trace_dir:
            os.makedirs(args.trace_dir, exist_ok=True)
            env["STREAMGAZE_MODSEL_TRACE_PATH"] = os.path.join(
                args.trace_dir, f"trace_shard{worker:02d}.jsonl"
            )

        log_path = os.path.join(work_dir, f"shard_{worker:02d}.log")
        log = open(log_path, "a" if persistent else "w")
        log_handles[worker] = log
        completed = sum(
            "response" in test
            for entry in shard_data
            for question in entry.get("questions", [])
            for test in question.get("test_info", [])
        )
        print(
            f"[shard {worker:02d}] GPU {worker_gpus[worker]}  "
            f"{len(shard_items[worker])} entries  cost~{shard_cost[worker]}s  "
            f"resume_responses={completed}  log={log_path}",
            flush=True,
        )
        processes[worker] = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT
        )

    failed = 0
    for worker, process in processes.items():
        return_code = process.wait()
        log_handles[worker].close()
        if return_code != 0:
            failed += 1
            print(
                f"[shard {worker:02d}] FAILED -> "
                f"{work_dir}/shard_{worker:02d}.log",
                flush=True,
            )
    if failed:
        raise RuntimeError(f"{failed} worker(s) failed. See shard logs in {work_dir}")

    merged = list(data)
    for worker, output in enumerate(shard_outputs):
        entries = shard_items[worker]
        part = _load_resume_output(output, [entry for _, entry in entries])
        if part is None:
            raise RuntimeError(f"Worker completed without producing {output}")
        for (index, _), result in zip(entries, part):
            merged[index] = result
        if persistent:
            _atomic_json_dump({"worker": worker, "gpu": worker_gpus[worker], "return_code": 0},
                              done_markers[worker])
    _atomic_json_dump(merged, args.output_file)

    stats = accuracy_stats(merged)
    accuracy, correct, total, skipped = (stats[key] for key in ("accuracy", "correct", "answered", "skipped"))
    print(f"[done] {len(merged)} entries -> {args.output_file}", flush=True)
    print(
        f"[acc]  {accuracy:.2f}%  ({correct}/{total} answered)  "
        f"skipped(no video)={skipped}  failed_shards={failed}  logs={work_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
