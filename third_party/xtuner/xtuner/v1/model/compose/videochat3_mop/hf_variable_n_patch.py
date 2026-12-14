"""Patch exported MoP trust-remote-code files for variable-N streaming eval.

Training uses data-driven routing inside XTuner. Hugging Face evaluation instead
loads ``modeling_videochat3.py`` and ``processing_videochat3.py`` copied from the
base checkpoint. The base supports a fixed number of modalities per turn but
not a sliding window whose turns have different counts. Apply the small runtime
patch at export time so closed-loop one/two/three-modality schedules work without
a manual post-export copy.
"""
from __future__ import annotations

from pathlib import Path


MARKER = "mop_eval_turn_ns"

_MODEL_ANCHOR = '''        N = max(1, int(getattr(self, "mop_eval_modalities_per_turn", 1)))
        idxs = getattr(self, "mop_eval_modality_indices", None) or list(range(N))
'''
_MODEL_REPLACEMENT = '''        # Variable-modality streaming eval: each turn in the sliding window may have
        # a different frame count. Group feature routing by the per-turn list so it
        # matches the processor's per-turn probe-token blocks.
        turn_ns = getattr(self, "mop_eval_turn_ns", None)
        if turn_ns:
            turn_idxs = getattr(self, "mop_eval_turn_idxs_flat", None)
            grid = image_grid_thw.tolist()
            spans, offset, img = [], 0, 0
            for ex, n in enumerate(turn_ns):
                for j in range(int(n)):
                    t, h, w = grid[img]
                    length = t * h * w
                    midx = turn_idxs[img] if turn_idxs is not None else j
                    spans.append((int(midx), ex, offset, length))
                    offset += length
                    img += 1
            return MoPRouting(token_spans=spans, num_examples=len(turn_ns),
                              num_modalities=len(self.mop_modalities))
        N = max(1, int(getattr(self, "mop_eval_modalities_per_turn", 1)))
        idxs = getattr(self, "mop_eval_modality_indices", None) or list(range(N))
'''

_PROCESSOR_SETUP_ANCHOR = '''            _mop_N = max(1, int(getattr(self, "mop_eval_modalities_per_turn", 1)))
            _mop_on = getattr(self, "mop_enabled", False)
            index = 0
'''
_PROCESSOR_SETUP_REPLACEMENT = '''            _mop_N = max(1, int(getattr(self, "mop_eval_modalities_per_turn", 1)))
            _mop_on = getattr(self, "mop_enabled", False)
            # Map the last image index of each variable-size turn to that turn's N.
            _turn_ns = getattr(self, "mop_eval_turn_ns", None)
            _last_to_n = None
            if _turn_ns:
                _last_to_n, _count = {}, 0
                for _n in _turn_ns:
                    _count += int(_n)
                    _last_to_n[_count - 1] = int(_n)
            index = 0
'''

_PROCESSOR_BLOCK_ANCHOR = '''                    if _mop_on and (index + 1) % _mop_N == 0:
                        repl = repl + self.probe_token * (
                            self.num_general_probes + self.num_specific_probes * _mop_N
                        )
'''
_PROCESSOR_BLOCK_REPLACEMENT = '''                    if _mop_on:
                        if _last_to_n is not None:
                            if index in _last_to_n:
                                repl = repl + self.probe_token * (
                                    self.num_general_probes + self.num_specific_probes * _last_to_n[index]
                                )
                        elif (index + 1) % _mop_N == 0:
                            repl = repl + self.probe_token * (
                                self.num_general_probes + self.num_specific_probes * _mop_N
                            )
'''


def _replace_once(text: str, anchor: str, replacement: str, filename: str) -> str:
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"cannot patch {filename}: expected one export-code anchor, found {count}"
        )
    return text.replace(anchor, replacement, 1)


def _patch_model(text: str) -> str:
    if MARKER in text:
        return text
    return _replace_once(text, _MODEL_ANCHOR, _MODEL_REPLACEMENT, "modeling_videochat3.py")


def _patch_processor(text: str) -> str:
    if MARKER in text:
        return text
    text = _replace_once(
        text,
        _PROCESSOR_SETUP_ANCHOR,
        _PROCESSOR_SETUP_REPLACEMENT,
        "processing_videochat3.py",
    )
    return _replace_once(
        text,
        _PROCESSOR_BLOCK_ANCHOR,
        _PROCESSOR_BLOCK_REPLACEMENT,
        "processing_videochat3.py",
    )


def patch_hf_export(hf_dir: str | Path) -> None:
    """Patch both copied inference files, validating all anchors before writing."""
    root = Path(hf_dir)
    model_path = root / "modeling_videochat3.py"
    processor_path = root / "processing_videochat3.py"
    if not model_path.is_file() or not processor_path.is_file():
        raise RuntimeError(f"MoP HF export is missing trust-remote-code files in {root}")

    model_text = _patch_model(model_path.read_text())
    processor_text = _patch_processor(processor_path.read_text())
    if MARKER not in model_text or MARKER not in processor_text:
        raise RuntimeError(f"variable-N marker missing after patching {root}")

    model_path.write_text(model_text)
    processor_path.write_text(processor_text)

