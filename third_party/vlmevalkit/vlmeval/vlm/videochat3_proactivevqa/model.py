"""VideoChat3 online streaming model for ProactiveVideoQA."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .streaming_video_base import (
    StreamingVideoModel,
    _format_time_tag,
    _round_span,
)
from .utils import smart_video_resize
from .temporal import PROTOCOL, IndexedMultiModalityExtractor, TemporalFrames, make_temporal_session_class


def _make_proactive_session_class(StreamingSession):
    class ProactiveStreamingSession(StreamingSession):
        def __init__(self, *args, extra_turns=None, target_fps=1.0, **kwargs):
            super().__init__(*args, **kwargs)
            self._extra_turns = list(extra_turns or [])
            self._target_fps = float(target_fps)

        def _user_content(
            self,
            frame,
            round_idx: int,
            include_question: bool,
            frame_max_pixels: int | None = None,
        ):
            base = super()._user_content(
                frame, round_idx, include_question, frame_max_pixels
            )
            old_tag = f"<{round_idx}s-{round_idx + 1}s>"
            new_tag = _format_time_tag(round_idx, self._target_fps)
            start, end = _round_span(round_idx, self._target_fps)
            hits = [
                t["content"]
                for t in self._extra_turns
                if start < float(t["time"]) <= end and t.get("content")
            ]
            if not hits:
                return [
                    {
                        **item,
                        "text": item["text"].replace(old_tag, new_tag, 1),
                    }
                    if item.get("type") == "text"
                    else item
                    for item in base
                ]
            merged = list(base)
            for idx, item in enumerate(merged):
                if item.get("type") == "text":
                    item = dict(item)
                    item["text"] = item["text"].replace(old_tag, new_tag, 1)
                    item["text"] = "\n".join(hits) + "\n" + item["text"]
                    merged[idx] = item
                    break
            return merged

    return ProactiveStreamingSession


class VideoChat3ProactiveVQA(StreamingVideoModel):
    INSTALL_REQ = False

    def __init__(
        self,
        model_path: str = None,
        max_rounds: int = 32,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.8,
        top_k: int = 20,
        target_fps: float | None = None,
        infer_fps: float | None = None,
        pvqa_protocol: str = "legacy",
        global_question: bool = True,
        attn_implementation: str = "flash_attention_2",
        device: str = "auto",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        encode_frame_size: tuple[int, int] | None = None,
        encode_frame_size_standby: tuple[int, int] | None = None,
        standby_high_res_frames: int | None = None,
        force_resize: bool = True,
        modalities: list | None = None,
        system_prompt: str | None = None,
        log_budget: bool = True,
        debug: bool = False,
        debug_log_path: str | None = None,
        debug_max_text_chars: int = 4000,
        **kwargs,  # absorb any extra VLMEvalKit kwargs; NOT forwarded to the engine
    ):
        super().__init__()
        if pvqa_protocol not in ("legacy", PROTOCOL):
            raise ValueError(f"unknown pvqa_protocol: {pvqa_protocol!r}")
        self.pvqa_protocol = pvqa_protocol
        temporal = pvqa_protocol == PROTOCOL
        if target_fps is None:
            target_fps = 4.0 if temporal else 1.0
        if infer_fps is None:
            infer_fps = 1.0 if temporal else target_fps
        if temporal and (target_fps != 4.0 or infer_fps != 1.0):
            raise ValueError("upstream-4fps requires target_fps=4 and infer_fps=1")
        if not temporal and infer_fps != target_fps:
            raise ValueError("legacy uses one decision per sampled frame; use upstream-4fps for packing")
        if standby_high_res_frames is None:
            standby_high_res_frames = 3 if temporal else 1
        if max_rounds < 1 or standby_high_res_frames < 0:
            raise ValueError("max_rounds must be positive and standby_high_res_frames nonnegative")
        self.model_path = model_path
        self.max_rounds = max_rounds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.target_fps = target_fps
        self.infer_fps = infer_fps
        self.global_question = bool(global_question)
        self.standby_high_res_frames = int(standby_high_res_frames)
        self.force_resize = bool(force_resize)
        self.log_budget = bool(log_budget)
        self._standby_high_res_remaining = 0

        # ---- MoP multi-modality eval config ----
        # `modalities` selects which modality stream(s) to feed per round (default rgb-only).
        # Canonical specific-probe-family index: rgb=0, depth=1, gaze=2 (foveated/gazedot are gaze
        # renderings -> index 2). Directory names sit as siblings of the RGB `videos/` dir.
        _MOD_IDX = {"rgb": 0, "depth": 1, "gaze": 2, "foveated": 2, "gazedot": 2}
        _MOD_DIR = {"rgb": "videos", "depth": "depth_videos",
                    "foveated": "foveated_videos", "gazedot": "gazedot_videos"}
        self.modalities = [m.lower() for m in (modalities or ["rgb"])]
        for m in self.modalities:
            if m not in _MOD_DIR:
                raise ValueError(f"unknown modality '{m}'; choose from {list(_MOD_DIR)}")
        self._modality_dirs = [_MOD_DIR[m] for m in self.modalities]
        self._modality_indices = [_MOD_IDX[m] for m in self.modalities]
        self._n_modalities = len(self.modalities)
        print(f"[VideoChat3ProactiveVQA] modalities={self.modalities} "
              f"(dirs={self._modality_dirs}, probe-family idx={self._modality_indices})", flush=True)

        _default_max_pixels = int(os.environ.get("MAX_PIXELS", 100352))
        if encode_frame_size is not None:
            self._frame_max_pixels = int(np.prod(encode_frame_size))
        else:
            self._frame_max_pixels = max_pixels or _default_max_pixels

        if encode_frame_size_standby is not None:
            self._frame_max_pixels_standby = int(np.prod(encode_frame_size_standby))
        else:
            # 放大一倍：线性尺寸 ×2 → 像素数 ×4
            self._frame_max_pixels_standby = self._frame_max_pixels * 4

        print(
            f"[VideoChat3ProactiveVQA] frame_max_pixels={self._frame_max_pixels}, "
            f"frame_max_pixels_standby={self._frame_max_pixels_standby}, "
            f"standby_high_res_frames={self.standby_high_res_frames}",
            flush=True,
        )

        from blip_live_mod.engine import (
            SYSTEM,
            StreamingSession,
            StreamEngine,
            VideoFrameExtractor,
            MultiModalityFrameExtractor,
        )

        self._SYSTEM = system_prompt if system_prompt is not None else SYSTEM
        self._VideoFrameExtractor = VideoFrameExtractor
        self._MultiModalityFrameExtractor = MultiModalityFrameExtractor
        self._ProactiveStreamingSession = _make_proactive_session_class(StreamingSession)
        if temporal:
            self._ProactiveStreamingSession = make_temporal_session_class(StreamingSession)
        self._session = None

        print(
            f"[VideoChat3ProactiveVQA] Loading engine from: {model_path}",
            flush=True,
        )
        # Only pass engine-known params; extra VLMEvalKit kwargs are intentionally dropped.
        # Processor global cap must cover standby frames.
        engine_max_pixels = max(self._frame_max_pixels, self._frame_max_pixels_standby)
        if max_pixels is not None:
            engine_max_pixels = max(engine_max_pixels, max_pixels)

        self._engine = StreamEngine(
            model_path,
            device=device,
            attn_implementation=attn_implementation,
            min_pixels=min_pixels,
            max_pixels=engine_max_pixels,
            debug=debug,
            debug_log_path=debug_log_path,
            debug_max_text_chars=debug_max_text_chars,
            **({"resize_images": False} if temporal and force_resize else {}),
        )

        # Tell the (MoP) checkpoint how many modality frames form one streaming turn and their
        # canonical probe-family indices, so the processor inserts Kg+Ks*N probes/turn and the model
        # routes them correctly. Harmless no-ops on the non-MoP base model / base processor.
        try:
            # `_build_mop_routing_images` lives on the INNER VideoChat3Model (`.model`); set on both
            # the outer CausalLM wrapper and the inner model so the routing picks it up.
            _targets = [self._engine.model, getattr(self._engine.model, "model", None)]
            for _t in _targets:
                if _t is not None:
                    _t.mop_eval_modalities_per_turn = self._n_modalities
                    _t.mop_eval_modality_indices = list(self._modality_indices)
            self._engine.processor.mop_eval_modalities_per_turn = self._n_modalities
            print(f"[VideoChat3ProactiveVQA] set mop_eval_modalities_per_turn={self._n_modalities}, "
                  f"indices={self._modality_indices} on model(+inner)+processor", flush=True)
        except Exception as e:
            print(f"[VideoChat3ProactiveVQA] (info) could not set MoP eval attrs: {e}", flush=True)

    def _resize_frame(self, frame: Image.Image, high_res: bool) -> Image.Image:
        if not self.force_resize:
            return frame
        w, h = frame.size
        max_px = (
            self._frame_max_pixels_standby if high_res else self._frame_max_pixels
        )
        h_bar, w_bar = smart_video_resize(
            num_frames=1,
            height=h,
            width=w,
            frame_min_pixels=28 * 28,
            frame_max_pixels=max_px,
            force_resize=True,
        )
        return frame.resize((w_bar, h_bar))

    def reset_session(self, question: str, extra_turns: list):
        self._standby_high_res_remaining = 0
        timing_kwargs = {} if self.pvqa_protocol == PROTOCOL else {"target_fps": self.target_fps}
        self._session = self._ProactiveStreamingSession(
            engine=self._engine,
            system=self._SYSTEM,
            question=question,
            question_time=0,
            max_rounds=self.max_rounds,
            global_question=self.global_question,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            extra_turns=extra_turns,
            **timing_kwargs,
        )

    def step(self, frame, round_idx: int) -> str:
        assert self._session is not None, "reset_session must be called before step"
        if self.pvqa_protocol == PROTOCOL:
            return self._step_temporal(frame, round_idx)

        is_after_standby = self._standby_high_res_remaining > 0
        if self._standby_high_res_remaining > 0:
            self._standby_high_res_remaining -= 1

        frame_max_pixels = (
            self._frame_max_pixels_standby
            if is_after_standby
            else self._frame_max_pixels
        )
        # `frame` is a list of N modality frames (MultiModalityFrameExtractor); resize each. The
        # standby high-res bump applies to ALL modalities (decision F).
        frames = frame if isinstance(frame, (list, tuple)) else [frame]
        frames = [self._resize_frame(fr, is_after_standby) for fr in frames]

        if self.log_budget:
            print(f"[Budget INFO]is_after_standby: {is_after_standby}, frame_max_pixels: {frame_max_pixels}, n_modalities: {len(frames)}")

        raw = self._session.step(
            frames, round_idx=round_idx, frame_max_pixels=frame_max_pixels
        )

        if "</Standby>" in raw:
            self._standby_high_res_remaining = self.standby_high_res_frames

        return raw

    def _step_temporal(self, batch: TemporalFrames, round_idx: int) -> str:
        if not isinstance(batch, TemporalFrames):
            raise TypeError("upstream-4fps requires a TemporalFrames batch")
        frames, caps, high_res_flags = [], [], []
        for images in batch.frames:
            high_res = self._standby_high_res_remaining > 0
            if high_res:
                self._standby_high_res_remaining -= 1
            frames.append([self._resize_frame(image, high_res) for image in images])
            caps.append(self._frame_max_pixels_standby if high_res else self._frame_max_pixels)
            high_res_flags.append(high_res)
        resized = TemporalFrames(frames, batch.spans, batch.modality_indices, caps)
        if self.log_budget:
            print(f"[Budget INFO] temporal_high_res={high_res_flags}, "
                  f"n_modalities={len(batch.modality_indices)}, remaining={self._standby_high_res_remaining}",
                  flush=True)
        raw = self._session.step(resized, round_idx, frame_max_pixels=max(caps))
        if "</Standby>" in raw:
            self._standby_high_res_remaining = self.standby_high_res_frames
        return raw

    def _modality_paths(self, rgb_video_path: str) -> list[str]:
        """Derive the per-modality video paths from the RGB path (sibling dirs, same filename)."""
        videos_dir = os.path.dirname(rgb_video_path)          # .../<TASK>/videos
        task_dir = os.path.dirname(videos_dir)                # .../<TASK>
        fname = os.path.basename(rgb_video_path)
        return [os.path.join(task_dir, d, fname) for d in self._modality_dirs]

    def _open_extractor(self, video_path: str):
        paths = self._modality_paths(video_path)
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Modality video missing: {p}. Multi-modality eval requires sibling modality "
                    f"dirs {self._modality_dirs} (only the EGO split has depth/foveated/gazedot)."
                )
        if self.pvqa_protocol == PROTOCOL:
            return IndexedMultiModalityExtractor(paths, target_fps=self.target_fps)
        return self._MultiModalityFrameExtractor(paths, target_fps=self.target_fps)
