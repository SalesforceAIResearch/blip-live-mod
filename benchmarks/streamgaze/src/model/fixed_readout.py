"""Fixed-modality controls for the StreamGaze hybrid-v2 protocol.

This wrapper intentionally keeps hybrid-v2's sparse prefix, dense 1 Hz tail,
sliding 32-observation session, proactive generations, and isolated binary
checkpoint readout.  The only changed variable is the visual input at every
round: RGB, foveated gaze, or RGB+foveated-gaze.
"""
from __future__ import annotations

import os

from model.streaming_policy import (
    LEGAL_MODALITIES,
    VideoChat3ProactiveVQAClosedLoop,
    uniform_round_indices,
)
from model.selector_readout import (
    SelectorReadout,
)


class FixedReadout(SelectorReadout):
    """Hybrid-v2 with a pinned modality instead of a learned selector."""

    def __init__(self):
        fixed = os.environ.get("STREAMGAZE_FIXED_MODALITY", "").strip().lower()
        if fixed not in LEGAL_MODALITIES:
            raise ValueError(
                "STREAMGAZE_FIXED_MODALITY must be one of "
                f"{', '.join(LEGAL_MODALITIES)}; got {fixed!r}"
            )
        self._fixed_modality = fixed
        super().__init__()
        self.TRACE_PROTOCOL = (
            "fixed_modality_sparse_prefix_then_dense_with_binary_readout"
        )
        self.WARMUP_MODE = f"fixed_{fixed}"
        print(
            "StreamGaze hybrid-v2 fixed-modality control: "
            f"{fixed} (selector disabled, proactive generations retained)",
            flush=True,
        )

    def name(self):
        return f"Fixed-Readout-{self._fixed_modality}"

    def _fixed_step(self, frame, round_idx: int) -> str:
        """Run one native proactive turn while pinning its visual input."""
        frames = frame if isinstance(frame, (list, tuple)) else [frame]
        modalities = self._combo[self._fixed_modality]
        subset = [frames[self._pos[modality]] for modality in modalities]
        indices = [self._idx[modality] for modality in modalities]

        self._fed.append((len(subset), indices))
        self._picks.append(self._fixed_modality)
        self._set_window_routing()

        # Bypass the closed-loop selector's step, but retain VideoChat3's
        # proactive generation and standby-driven resolution state.
        raw = super(VideoChat3ProactiveVQAClosedLoop, self).step(
            subset, round_idx
        )
        self._emitted.append(None)
        self._hist.append(self._fixed_modality)
        self._n_rounds += 1
        return raw

    def step(self, frame, round_idx: int) -> str:
        return self._fixed_step(frame, round_idx)

    def _warm_start_rgb(self, active: dict) -> None:
        """Run real fixed-modality turns at the same sparse prefix timestamps."""
        round_indices = uniform_round_indices(
            active["policy_start_round"], self._warmup_frames
        )
        active["warmup_frame_rounds"] = round_indices
        active["warmup_generation"] = 0
        active["warmup_raw"] = "</Silence>"
        active["warmup_emitted"] = self._fixed_modality
        if not round_indices:
            return

        raw = "</Silence>"
        for round_index in round_indices:
            raw = self._fixed_step(
                active["extractor"].get_frame_at_round(round_index), round_index
            )
        active["raw"] = raw
        active["warmup_raw"] = raw
        active["warmup_emitted"] = self._fixed_modality
        active["warmup_generation"] = len(round_indices)
        print(
            "StreamGaze fixed sparse prefix: "
            f"modality={self._fixed_modality} steps={len(round_indices)} "
            f"through_round={active['policy_start_round']}",
            flush=True,
        )

    def _checkpoint_answer(self, inp: str, final_raw: str, active: dict):
        answer, trace = super()._checkpoint_answer(inp, final_raw, active)
        trace["fixed_modality"] = self._fixed_modality
        return answer, trace
