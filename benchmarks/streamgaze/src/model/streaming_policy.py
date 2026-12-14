"""Causal RGB/gaze policy for the StreamGaze checkpoint readout.
Uniformly sample an RGB prefix, then run the learned one-second policy
starting ten seconds before the first checkpoint.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList

from model.modelclass import Model


LEGAL_MODALITIES = ("rgb", "gaze", "rgb+gaze")
_QUESTION_RE = re.compile(r"\nQuestion:\s*(.*?)\n\s*If you", re.DOTALL)
_MODALITY_RE = re.compile(r"<mod>\s*([a-zA-Z+]+)\s*</mod>")


def uniform_round_indices(stop_round: int, max_frames: int) -> list[int]:
    """Uniformly sample distinct policy rounds from ``[0, stop_round)``."""
    stop_round = max(0, int(stop_round))
    max_frames = max(0, int(max_frames))
    count = min(stop_round, max_frames)
    if count == 0:
        return []
    return np.linspace(0, stop_round - 1, num=count, dtype=int).tolist()


def policy_start_round(
    first_checkpoint: float, preroll_seconds: float, target_fps: float
) -> int:
    """Return the first full-rate round without crossing the warm-start boundary."""
    start_seconds = max(0.0, float(first_checkpoint) - float(preroll_seconds))
    return max(0, int(start_seconds * float(target_fps)))


def _install_evaluator_import_paths() -> None:
    root = str(Path(__file__).resolve().parents[4])
    paths = (
        root,
        os.path.join(root, "third_party", "vlmevalkit"),
        os.path.join(root, "third_party", "vlmevalkit", "closedloop_eval"),
    )
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)


_install_evaluator_import_paths()

from model_closedloop import (  # noqa: E402
    DEFAULT,
    VideoChat3ProactiveVQAClosedLoop,
    _insert_mod,
)


def extract_streamgaze_question(prompt: str) -> str:
    """Recover the benchmark question from its fixed Yes/No prompt."""
    match = _QUESTION_RE.search(prompt or "")
    return match.group(1).strip() if match else str(prompt).strip()


def response_tag_to_yes_no(raw: str) -> str:
    """Convert the policy's state at a checkpoint to the released metric format."""
    clean = (raw or "").lstrip()
    if clean.startswith("</Response>"):
        return "Yes"
    if clean.startswith(("</Silence>", "</Standby>")):
        return "No"
    # This fallback makes diagnostics readable if a checkpoint ignores its
    # proactive format and directly follows the Yes/No wording.
    word = re.search(r"\b(yes|no)\b", clean, flags=re.IGNORECASE)
    return word.group(1).capitalize() if word else "No"


def _last_subsequence(sequence: Sequence[int], pattern: Sequence[int]) -> int:
    if not pattern or len(pattern) > len(sequence):
        return -1
    for index in range(len(sequence) - len(pattern), -1, -1):
        if list(sequence[index:index + len(pattern)]) == list(pattern):
            return index
    return -1


def _contains_subsequence(sequence: Sequence[int], pattern: Sequence[int]) -> bool:
    return _last_subsequence(sequence, pattern) >= 0


class LegalModalityLogitsProcessor(LogitsProcessor):
    """Constrain only an open ``<mod>`` span to the available StreamGaze choices."""

    def __init__(self, tokenizer, choices: Sequence[str] = LEGAL_MODALITIES):
        self.openings = tuple(
            tuple(tokenizer.encode(value, add_special_tokens=False))
            for value in ("<mod>", " <mod>", "\n<mod>")
        )
        self.closing = tuple(tokenizer.encode("</mod>", add_special_tokens=False))
        self.candidates = tuple(
            tuple(tokenizer.encode(f"{choice}</mod>", add_special_tokens=False))
            for choice in choices
        )
        if any(not value for value in self.openings + (self.closing,) + self.candidates):
            raise ValueError("tokenizer produced an empty modality-control token sequence")

    def _legal_next(self, sequence: Sequence[int]) -> tuple[int, ...] | None:
        start = opening_len = -1
        for opening in self.openings:
            candidate_start = _last_subsequence(sequence, opening)
            if candidate_start > start:
                start, opening_len = candidate_start, len(opening)
        if start < 0:
            return None

        suffix = tuple(sequence[start + opening_len:])
        if _contains_subsequence(suffix, self.closing):
            return None
        active = [
            candidate
            for candidate in self.candidates
            if candidate[:len(suffix)] == suffix and len(candidate) > len(suffix)
        ]
        if not active:
            return None
        return tuple(dict.fromkeys(candidate[len(suffix)] for candidate in active))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        output = scores.clone()
        for row in range(input_ids.shape[0]):
            legal = self._legal_next(input_ids[row].tolist())
            if legal is None:
                continue
            output[row].fill_(float("-inf"))
            output[row, list(legal)] = scores[row, list(legal)]
        return output


def install_legal_modality_constraint(model, tokenizer) -> LegalModalityLogitsProcessor:
    """Attach the three-choice constraint to this model instance's generation path."""
    processor = LegalModalityLogitsProcessor(tokenizer)
    original_generate = model.generate

    def constrained_generate(*args, **kwargs):
        configured = kwargs.pop("logits_processor", None)
        processors = LogitsProcessorList(list(configured or []))
        processors.append(processor)
        return original_generate(*args, logits_processor=processors, **kwargs)

    model.generate = constrained_generate
    return processor


class _AlignedDecordExtractor:
    """Read temporally aligned RGB/foveated frames lazily at the policy FPS."""

    def __init__(self, paths: Sequence[str], target_fps: float, num_threads: int = 1):
        import decord

        self._readers = [
            decord.VideoReader(
                path, ctx=decord.cpu(0), num_threads=max(1, int(num_threads))
            )
            for path in paths
        ]
        self._native_fps = [float(reader.get_avg_fps()) or 30.0 for reader in self._readers]
        self._target_fps = float(target_fps)
        self._rounds = min(
            int(len(reader) / fps * self._target_fps)
            for reader, fps in zip(self._readers, self._native_fps)
        )

    def get_total_rounds(self) -> int:
        return self._rounds

    def get_frame_at_round(self, round_index: int) -> list[Image.Image]:
        timestamp = round_index / self._target_fps
        frames = []
        for reader, fps in zip(self._readers, self._native_fps):
            index = min(int(round(timestamp * fps)), len(reader) - 1)
            frames.append(Image.fromarray(np.asarray(reader[index].asnumpy())))
        return frames

    def get_rgb_frames_at_rounds(self, round_indices: Sequence[int]) -> list[Image.Image]:
        """Decode a batch of RGB-only warm-start frames at absolute policy rounds."""
        if not round_indices:
            return []
        reader = self._readers[0]
        native_fps = self._native_fps[0]
        indices = [
            min(
                int(round(int(round_index) / self._target_fps * native_fps)),
                len(reader) - 1,
            )
            for round_index in round_indices
        ]
        return [
            Image.fromarray(np.asarray(frame))
            for frame in reader.get_batch(indices).asnumpy()
        ]

    def close(self) -> None:
        self._readers.clear()


class StreamingPolicy(VideoChat3ProactiveVQAClosedLoop, Model):
    """Three-choice RGB/gaze closed-loop policy with a StreamGaze ``Run`` API."""

    TRACE_PROTOCOL = "uniform_rgb_warmstart_then_closed_loop"
    WARMUP_MODE = "rgb"

    def __init__(self):
        # Match the proven PVQA closed-loop launcher. Without explicit limits,
        # every worker creates hundreds of CPU threads; eight workers produced
        # >400 runnable threads on a 96-core node and starved the GPUs.
        torch_threads = int(os.environ.get("TORCH_THREADS", "3"))
        torch.set_num_threads(torch_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch permits setting this only before inter-op work begins.
            pass
        try:
            import cv2

            cv2.setNumThreads(1)
        except ImportError:
            pass

        model_path = os.environ["STREAMGAZE_MODEL_PATH"]
        foveated_root = os.environ["STREAMGAZE_FOVEATED_VIDEO_ROOT"]
        if not os.path.isdir(foveated_root):
            raise FileNotFoundError(f"foveated StreamGaze root not found: {foveated_root}")
        self.foveated_root = foveated_root
        self._trace_path = os.environ.get("STREAMGAZE_MODSEL_TRACE_PATH")
        self._trace_keys = set()
        self._load_trace_keys()
        self._last_trace = None
        self._active_stream = None
        self._prepared_first_checkpoints = {}
        self._decord_threads = int(os.environ.get("STREAMGAZE_DECORD_THREADS", "1"))
        self._progress_every = int(os.environ.get("STREAMGAZE_PROGRESS_EVERY", "100"))
        self._warmup_frames = int(os.environ.get("STREAMGAZE_WARMUP_FRAMES", "32"))
        self._policy_preroll_seconds = float(
            os.environ.get("STREAMGAZE_POLICY_PREROLL_SECONDS", "10")
        )
        if self._warmup_frames < 0:
            raise ValueError("STREAMGAZE_WARMUP_FRAMES must be >= 0")
        if self._policy_preroll_seconds < 0:
            raise ValueError("STREAMGAZE_POLICY_PREROLL_SECONDS must be >= 0")

        print(f"Loading StreamGaze modality-on-demand checkpoint: {model_path}", flush=True)
        super().__init__(
            model_path=model_path,
            gaze_stream="foveated",
            max_rounds=int(os.environ.get("STREAMGAZE_MAX_ROUNDS", "32")),
            max_tokens=int(os.environ.get("STREAMGAZE_MAX_TOKENS", "128")),
            target_fps=float(os.environ.get("STREAMGAZE_FPS", "1.0")),
            temperature=float(os.environ.get("STREAMGAZE_TEMPERATURE", "0.7")),
            top_p=float(os.environ.get("STREAMGAZE_TOP_P", "1.0")),
            top_k=int(os.environ.get("STREAMGAZE_TOP_K", "20")),
            standby_high_res_frames=int(
                os.environ.get("STREAMGAZE_STANDBY_HIGH_RES_FRAMES", "1")
            ),
            log_budget=False,
            encode_frame_size=(128, 784),
            encode_frame_size_standby=(512, 784),
        )
        if self._warmup_frames > self.max_rounds:
            raise ValueError(
                "STREAMGAZE_WARMUP_FRAMES cannot exceed STREAMGAZE_MAX_ROUNDS; "
                "raise both together for a 64-frame ablation"
            )

        # The parent supports seven choices and opens three PVQA streams. StreamGaze has
        # aligned RGB/foveated streams only, so expose exactly the three valid subsets.
        self._combo = {
            "rgb": ["rgb"],
            "gaze": ["foveated"],
            "rgb+gaze": ["rgb", "foveated"],
        }
        self._pos = {"rgb": 0, "foveated": 1}
        self._idx = {"rgb": 0, "foveated": 2}
        self._legal_processor = install_legal_modality_constraint(
            self._engine.model, self._engine.processor.tokenizer
        )
        print(
            "StreamGaze policy choices constrained to: rgb, gaze, rgb+gaze",
            flush=True,
        )
        print(
            "StreamGaze hybrid protocol: "
            f"uniform_rgb_warmstart={self._warmup_frames} "
            f"policy_preroll={self._policy_preroll_seconds:g}s",
            flush=True,
        )

    def name(self):
        return "BLIP-Live-MoD"

    def _foveated_path(self, rgb_path: str) -> str:
        return os.path.join(self.foveated_root, os.path.basename(rgb_path))

    def prepare_streamgaze_question(
        self, *, file: str, prompt: str, first_checkpoint: float
    ) -> None:
        """Register the canonical first checkpoint, including on resumed runs."""
        question = extract_streamgaze_question(prompt)
        key = (os.path.abspath(file), question)
        self._prepared_first_checkpoints[key] = float(first_checkpoint)

    @staticmethod
    def _trace_key(payload: dict) -> tuple[str, float, str]:
        return (
            str(payload["video"]),
            float(payload["checkpoint"]),
            str(payload["question"]),
        )

    def _load_trace_keys(self) -> None:
        """Load completed checkpoints and repair only an interrupted last row."""
        if not self._trace_path or not os.path.exists(self._trace_path):
            return
        with open(self._trace_path, "rb+") as trace:
            while True:
                offset = trace.tell()
                line = trace.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    key = self._trace_key(json.loads(line))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    if trace.read().strip():
                        raise ValueError(
                            f"corrupt interior trace row in {self._trace_path} "
                            f"at byte {offset}"
                        ) from exc
                    print(
                        f"[resume] truncating interrupted trace row at byte {offset}: "
                        f"{self._trace_path}",
                        flush=True,
                    )
                    trace.truncate(offset)
                    break
                if key in self._trace_keys:
                    raise ValueError(
                        f"duplicate StreamGaze checkpoint {key!r} in {self._trace_path}"
                    )
                self._trace_keys.add(key)
        if self._trace_keys:
            print(
                f"[resume] loaded {len(self._trace_keys)} completed trace checkpoints "
                f"from {self._trace_path}",
                flush=True,
            )

    def _write_trace(self, payload: dict) -> None:
        self._last_trace = payload
        if not self._trace_path:
            return
        key = self._trace_key(payload)
        if key in self._trace_keys:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self._trace_path)), exist_ok=True)
        with open(self._trace_path, "a") as output:
            output.write(json.dumps(payload, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        self._trace_keys.add(key)

    def _close_active_stream(self) -> None:
        if self._active_stream is not None:
            self._active_stream["extractor"].close()
            self._active_stream = None

    def _start_stream(
        self,
        key,
        file: str,
        gaze_file: str,
        question: str,
        first_checkpoint: float,
    ) -> None:
        self._close_active_stream()
        self._qid = f"{os.path.basename(file)}::{question}"
        self._cur_sched = None
        self._fed = []
        self._next = DEFAULT
        self._picks = []
        self._emitted = []
        self._hist = []
        self.reset_session(question=question, extra_turns=[])
        extractor = _AlignedDecordExtractor(
            [file, gaze_file],
            target_fps=self.target_fps,
            num_threads=self._decord_threads,
        )
        start_round = min(
            policy_start_round(
                first_checkpoint,
                self._policy_preroll_seconds,
                self.target_fps,
            ),
            extractor.get_total_rounds(),
        )
        self._active_stream = {
            "key": key,
            "extractor": extractor,
            "first_checkpoint": float(first_checkpoint),
            "policy_start_round": start_round,
            "round": start_round,
            "raw": "</Silence>",
        }
        self._warm_start_rgb(self._active_stream)

    def Run(
        self,
        file,
        inp,
        start_time=None,
        end_time=None,
        question_time=None,
        omni=False,
        proactive=False,
        salience_map_path=None,
    ):
        del question_time, omni, proactive, salience_map_path
        started = time.time()
        start = float(start_time or 0)
        end = float(end_time or 0)
        if start != 0:
            raise ValueError("StreamGaze modality-on-demand currently requires a [0, t] prefix")

        gaze_file = self._foveated_path(file)
        if not os.path.isfile(gaze_file):
            print(f"Foveated video not found: {gaze_file}", flush=True)
            return " ", 0

        question = extract_streamgaze_question(inp)
        requested_rounds = max(1, int((end - start) * self.target_fps))
        key = (os.path.abspath(file), question)
        first_checkpoint = self._prepared_first_checkpoints.get(key, end)
        if first_checkpoint > end:
            raise ValueError(
                f"first checkpoint {first_checkpoint:g}s exceeds requested {end:g}s"
            )

        # The benchmark supplies chronological checkpoints. Reuse one live
        # session and advance only the new seconds. On resume, the canonical
        # first checkpoint still fixes the same warm-start/preroll boundary.
        started_new_stream = False
        try:
            if (
                self._active_stream is None
                or self._active_stream["key"] != key
                or requested_rounds < self._active_stream["round"]
            ):
                self._start_stream(
                    key,
                    file,
                    gaze_file,
                    question,
                    first_checkpoint,
                )
                started_new_stream = True

            active = self._active_stream
            rounds = min(requested_rounds, active["extractor"].get_total_rounds())
            first_new_round = active["round"]
            for round_index in range(first_new_round, rounds):
                active["raw"] = self.step(
                    active["extractor"].get_frame_at_round(round_index),
                    round_idx=round_index,
                )
                completed = round_index + 1
                if self._progress_every > 0 and completed % self._progress_every == 0:
                    print(
                        f"StreamGaze MoD progress: video={os.path.basename(file)} "
                        f"checkpoint={end:g}s round={completed}/{rounds}",
                        flush=True,
                    )
            active["round"] = rounds
        except Exception:
            self._close_active_stream()
            raise

        final_raw = active["raw"]
        answer, readout_trace = self._checkpoint_answer(inp, final_raw, active)
        trace_payload = {
                "video": os.path.basename(file),
                "checkpoint": end,
                "question": question,
                "fed": list(self._picks),
                "emitted": list(self._emitted),
                "history_mod": list(self._hist),
                "new_rounds": rounds - first_new_round,
                "new_warmup_generations": int(
                    started_new_stream and active["warmup_generation"]
                ),
                "protocol": self.TRACE_PROTOCOL,
                "first_checkpoint": active["first_checkpoint"],
                "policy_start_round": active["policy_start_round"],
                "warmup_modality": self.WARMUP_MODE,
                "warmup_frame_rounds": list(active["warmup_frame_rounds"]),
                "warmup_raw": active["warmup_raw"],
                "warmup_emitted": active["warmup_emitted"],
                "final_raw": final_raw,
                "response": answer,
            }
        trace_payload.update(readout_trace)
        self._write_trace(trace_payload)
        elapsed = time.time() - started
        print(
            f"StreamGaze hybrid MoD: {answer} | rounds={rounds} "
            f"new={rounds - first_new_round} "
            f"final={final_raw!r} ({elapsed:.2f}s)",
            flush=True,
        )
        return answer, elapsed

    def __del__(self):
        try:
            self._close_active_stream()
        except Exception:
            pass
