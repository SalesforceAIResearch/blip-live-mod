"""Opt-in upstream PVQA timeline: four timestamps per one-second decision.

Keep time and modality as separate axes. A TemporalFrames instance contains
one list of simultaneous modality images for each timestamp, never a flat
list whose meaning depends on the caller. The legacy image-turn path does
not use this module.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math

from PIL import Image

from .streaming_video_base import (
    _compute_stream_rounds, _format_time, _parse_raw_answer, _round_span,
)

PROTOCOL = "upstream-4fps"


@dataclass
class TemporalFrames:
    frames: list[list[Image.Image]]
    spans: list[tuple[float, float]]
    modality_indices: list[int]
    max_pixels: list[int] | None = None

    def __post_init__(self):
        if not self.frames or len(self.frames) != len(self.spans):
            raise ValueError("one span is required per temporal frame")
        if not self.modality_indices or any(
            len(images) != len(self.modality_indices) for images in self.frames
        ):
            raise ValueError("each timestamp must contain the same selected modalities")
        if self.max_pixels is not None and len(self.max_pixels) != len(self.frames):
            raise ValueError("one resolution cap is required per timestamp")

    def select(self, positions, modality_indices):
        return replace(self, frames=[[images[p] for p in positions] for images in self.frames],
                       modality_indices=list(modality_indices))


class IndexedFrameExtractor:
    """Upstream Decord sampling without a background thread or swallowed errors."""
    def __init__(self, video_path, target_fps=4.0):
        from decord import VideoReader, cpu

        self._reader = None
        if not math.isfinite(target_fps) or target_fps <= 0:
            raise ValueError("target_fps must be positive and finite")
        self._reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        self.original_fps = float(self._reader.get_avg_fps())
        self.total_frames = len(self._reader)
        if not math.isfinite(self.original_fps) or self.original_fps <= 0 or self.total_frames < 1:
            self.close()
            raise ValueError(f"invalid video metadata: {video_path}")
        self.target_fps = float(target_fps)
        self.duration = self.total_frames / self.original_fps
        self.num_extracted_frames = int(self.duration * target_fps)

    def get_frame_at_round(self, sample_idx):
        if self._reader is None or sample_idx >= self.num_extracted_frames:
            raise StopIteration
        if sample_idx < 0:
            raise ValueError("sample index must be nonnegative")
        index = min(round(sample_idx * self.original_fps / self.target_fps), self.total_frames - 1)
        return Image.fromarray(self._reader[index].asnumpy())

    def get_total_rounds(self):
        return self.num_extracted_frames

    def close(self):
        self._reader = None


class IndexedMultiModalityExtractor:
    def __init__(self, paths, target_fps=4.0):
        self.readers = []
        try:
            for path in paths:
                self.readers.append(IndexedFrameExtractor(path, target_fps))
        except Exception:
            self.close()
            raise

    def get_frame_at_round(self, sample_idx):
        return [reader.get_frame_at_round(sample_idx) for reader in self.readers]

    def get_total_rounds(self):
        return min(reader.get_total_rounds() for reader in self.readers)

    def close(self):
        for reader in self.readers:
            reader.close()


def generate_temporal_stream(model, meta):
    """Same 1-Hz output schema as legacy, with four sampled moments per turn."""
    model.reset_session(question=meta["question"], extra_turns=meta["extra_turns"])
    records = []
    extractor = model._open_extractor(meta["video_path"])
    try:
        for round_idx in range(_compute_stream_rounds(meta, model.infer_fps)):
            moments, spans = [], []
            for offset in range(4):
                sample_idx = round_idx * 4 + offset
                try:
                    moments.append(extractor.get_frame_at_round(sample_idx))
                except StopIteration:
                    break
                spans.append(_round_span(sample_idx, model.target_fps))
            if not moments:
                break
            frames = TemporalFrames(moments, spans, list(model._modality_indices))
            raw = model.step(frames, round_idx)
            answerable, content = _parse_raw_answer(raw)
            records.append({"video_span": list(_round_span(round_idx, model.infer_fps)),
                            "answerable": answerable, "model_response": content, "raw_answer": raw})
            if len(moments) < 4:
                break
    finally:
        extractor.close()
    return json.dumps({"question_id": meta["qid"], "question": meta["question"],
                       "pvqa_protocol": PROTOCOL, "records": records}, ensure_ascii=False)


def make_temporal_session_class(StreamingSession):
    class TemporalStreamingSession(StreamingSession):
        def __init__(self, *args, extra_turns=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._extra_turns = list(extra_turns or [])
            self._routing_by_round = {}

        def _user_content(self, batch, round_idx, include_question, frame_max_pixels=None):
            if not isinstance(batch, TemporalFrames):
                raise TypeError("the 4-fps session requires explicit temporal/modality axes")
            content = []
            for i, (images, (start, end)) in enumerate(zip(batch.frames, batch.spans)):
                cap = batch.max_pixels[i] if batch.max_pixels is not None else frame_max_pixels
                for image in images:
                    item = {"type": "image", "image": image}
                    if cap is not None:
                        item.update(min_pixels=28 * 28, max_pixels=cap)
                    content.append(item)
                text = f"<{_format_time(start)}s-{_format_time(end)}s>"
                if i == 0 and include_question and self.question:
                    text = self.question + "\n" + text
                content.append({"type": "text", "text": text})
                subtitles = [t["content"] for t in self._extra_turns
                             if t.get("content") and start < float(t["time"]) <= end]
                if subtitles:
                    content.append({"type": "text", "text": "\n".join(subtitles)})
            return content

        def _append_turn(self, batch, round_idx, frame_max_pixels=None):
            super()._append_turn(batch, round_idx, frame_max_pixels)
            self._routing_by_round[round_idx] = [list(batch.modality_indices) for _ in batch.frames]
            self._routing_by_round = {r: groups for r, groups in self._routing_by_round.items()
                                      if r >= self._window_start_round}
            # One Kg+Ks*N block per timestamp, not per one-second decision.
            groups = [indices for groups in self._routing_by_round.values() for indices in groups]
            turn_ns = [len(indices) for indices in groups]
            flat = [index for indices in groups for index in indices]
            for target in (self.engine.model, getattr(self.engine.model, "model", None), self.engine.processor):
                if target is not None:
                    target.mop_eval_turn_ns = turn_ns
                    target.mop_eval_turn_idxs_flat = flat
                    target.mop_eval_modalities_per_turn = len(batch.modality_indices)
                    target.mop_eval_modality_indices = list(batch.modality_indices)

        def reset(self):
            super().reset()
            self._routing_by_round = {}

    return TemporalStreamingSession
