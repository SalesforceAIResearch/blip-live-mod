"""Predict the next input, preserve the action in chat history, strip it for the PAUC judge."""
from __future__ import annotations

import re

from vlmeval.vlm.videochat3_proactivevqa.model import VideoChat3ProactiveVQA
from vlmeval.vlm.videochat3_proactivevqa.temporal import TemporalFrames

from modality_selection.choices import TEXT_CHOICES, canonical_text, modalities_for

_MOD_RE = re.compile(r"<mod>\s*([a-zA-Z+]+)\s*</mod>")
_STRIP_RE = re.compile(r"\s*<mod>.*?</mod>")
_DANGLING_RE = re.compile(r"\s*<mod>[^<]*$")   # generation truncated mid-span by max_tokens
_TAG_RE = re.compile(r"^(\s*</(?:Silence|Standby|Response)>)")

DEFAULT = "rgb"


def _insert_mod(raw: str, name: str) -> str:
    """Put ` <mod>name</mod>` right after the interaction tag, as the training format has it."""
    m = _TAG_RE.match(raw)
    if not m:
        return f"{raw} <mod>{name}</mod>".strip()
    return f"{m.group(1)} <mod>{name}</mod>{raw[m.end():]}"


class VideoChat3ProactiveVQAClosedLoop(VideoChat3ProactiveVQA):
    def __init__(self, gaze_stream="foveated", **kwargs):
        super().__init__(modalities=["rgb", "depth", gaze_stream], **kwargs)
        self._gaze = gaze_stream
        self._combo = {
            text: [gaze_stream if name == "gaze" else name for name in modalities_for(text)]
            for text in TEXT_CHOICES
        }
        self._pos = {"rgb": 0, "depth": 1, gaze_stream: 2}
        self._idx = {"rgb": 0, "depth": 1, gaze_stream: 2}
        self._n_parse_fail = 0
        self._n_repaired = 0
        self._n_rounds = 0

    def _set_window_routing(self) -> None:
        # Publish per-turn frame counts and modality indices for the turns
        # currently inside the sliding window, so probe TOKENS (processor) and probe FEATURES (model)
        # are grouped per turn even though turns have different modality counts.
        w = self._fed[-self.max_rounds:] if self.max_rounds else self._fed
        turn_ns = [n for n, _ in w]
        turn_idxs_flat = [ix for _, ixs in w for ix in ixs]
        cur_n, cur_idxs = w[-1] if w else (1, [0])
        for t in [self._engine.model, getattr(self._engine.model, "model", None)]:
            if t is not None:
                t.mop_eval_turn_ns = turn_ns
                t.mop_eval_turn_idxs_flat = turn_idxs_flat
                t.mop_eval_modalities_per_turn = cur_n
                t.mop_eval_modality_indices = list(cur_idxs)
        self._engine.processor.mop_eval_turn_ns = turn_ns
        self._engine.processor.mop_eval_modalities_per_turn = cur_n

    def generate_inner(self, message: list, dataset=None) -> str:
        self._fed = []            # (n_frames, [modality_idx]) per turn, for window routing
        self._next = DEFAULT      # emitted-name of what to feed next round
        self._picks = []          # what was actually fed, per round
        self._emitted = []        # what the model asked for, per round
        self._hist = []           # <mod> name written into history at each turn (predict-next)
        return super().generate_inner(message, dataset)

    def step(self, frame, round_idx):
        pick = self._next
        mods = self._combo.get(pick, [DEFAULT])
        indices = [self._idx[mm] for mm in mods]
        if isinstance(frame, TemporalFrames):
            subset = frame.select([self._pos[mm] for mm in mods], indices)
        else:
            frames = frame if isinstance(frame, (list, tuple)) else [frame]
            subset = [frames[self._pos[mm]] for mm in mods]
        self._fed.append((len(mods), indices))
        self._picks.append(pick)
        if not isinstance(frame, TemporalFrames):
            self._set_window_routing()

        raw = super().step(subset, round_idx)              # history keeps the tag via _last_answer

        m = _MOD_RE.search(raw or "")
        try:
            emitted = canonical_text(m.group(1)) if m else None
        except KeyError:
            emitted = None
        self._emitted.append(emitted)
        if emitted is None:
            self._next = DEFAULT
            self._n_parse_fail += 1
        else:
            self._next = emitted

        # A missing action feeds RGB next; record the same choice in history.
        if emitted is None:
            hist_name = DEFAULT
            self._n_repaired += 1
            self._session._last_answer = _insert_mod(raw or "", DEFAULT)
        else:
            hist_name = emitted
        self._hist.append(hist_name)
        self._n_rounds += 1

        clean = _STRIP_RE.sub("", raw or "")
        clean = _DANGLING_RE.sub("", clean)
        return clean.strip()
