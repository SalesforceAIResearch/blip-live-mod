"""Modality-selection (Phase 2) tokenize function for VideoChat3-MoP.

Adds exactly one thing on top of the MoP tokenize fn: a **decoupled, token-level loss mask** for the
plain-text modality string the assistant emits after its interaction tag,

    </Silence> <mod>rgb+depth</mod>

`ChatMsg.loss` is whole-turn, so it would supervise the interaction token and the modality string
together. That is wrong for us: the interaction mask is tuned for the interaction signal, and its
`loss:false` middle-`</Standby>` turns are exactly where the modality varies. The data build
(`convert_ego_to_modsel.py`) therefore sets the turn's `loss` to (act_loss OR mod_loss) -- so the
turn's tokens reach the labels at all -- and ships two per-turn flags in `modsel_flags`; here we split
them back apart at the token level:

    act=1 mod=1 -> keep everything (no-op)
    act=1 mod=0 -> mask the modality span
    act=0 mod=1 -> mask everything in the turn EXCEPT the modality span
    act=0 mod=0 -> turn already fully masked upstream (no-op)

Locating the spans without duplicating chat-template logic:
  * a `loss=True` assistant message contributes ALL of its tokens as labels, and is bracketed by
    IGNORE_INDEX on both sides (the preceding user turn, and the `sep` appended after it), so every
    **maximal contiguous non-IGNORE run** in `labels` is exactly one supervised assistant turn, in
    order. The k-th run therefore pairs with the k-th turn whose (act or mod) flag is set.
  * inside a run, the modality span is found by exact token-subsequence match of the emitted string
    (shipped per-turn in `modsel_strings`, leading space included). Verified stable: ' <mod>X</mod>'
    encodes identically standalone and in context, for every tag/combo/trailing-text combination.
"""
from pydantic import ConfigDict

from xtuner.utils import IGNORE_INDEX

from ..data_item import VideoChat3DataItem
from .videochat3_mop_tokenize_fn import VideoChat3MoPTokenizeFunction, VideoChat3MoPTokenizeFnConfig


def _supervised_runs(labels):
    """Maximal contiguous spans of non-IGNORE labels -> [(start, end)) , one per supervised turn."""
    runs = []
    start = None
    for i, l in enumerate(labels):
        if l != IGNORE_INDEX:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(labels)))
    return runs


def _find_sub(seq, sub, lo, hi):
    """Index of `sub` inside seq[lo:hi], or -1."""
    n = len(sub)
    if n == 0:
        return -1
    for i in range(lo, hi - n + 1):
        if seq[i:i + n] == sub:
            return i
    return -1


class VideoChat3ModSelTokenizeFunction(VideoChat3MoPTokenizeFunction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._modsel_cache: dict[str, list[int]] = {}
        self._hash_str = self._hash_str + "_modsel"

    def _mod_ids(self, s: str) -> list[int]:
        if s not in self._modsel_cache:
            self._modsel_cache[s] = self.tokenizer.encode(s, add_special_tokens=False)
        return self._modsel_cache[s]

    def _apply_modsel_masks(self, ret: VideoChat3DataItem, data_item: dict) -> None:
        flags = data_item.get("modsel_flags")
        strings = data_item.get("modsel_strings")
        if not flags or not strings:
            return  # dataset without modality supervision (VisCoP / plain proactive) -- untouched
        input_ids, labels = ret["input_ids"], ret["labels"]
        runs = _supervised_runs(labels)
        # turns whose tokens survive into the labels, in the same order the runs appear
        supervised = [(i, a, m) for i, (a, m) in enumerate(flags) if a or m]
        # Pairing runs to turns positionally only works if the counts agree. Fewer runs is legitimate
        # ONLY when the sample was truncated (its tail turns never reached the labels); anything else
        # means `messages[*].loss` disagrees with `modsel_flags`, which would silently shift every
        # pairing and mask the wrong tokens -- and it is invisible downstream because 95% of turns
        # emit the same ' <mod>rgb</mod>' string.
        truncated = self.max_length is not None and len(input_ids) >= self.max_length
        if len(runs) != len(supervised) and not (truncated and len(runs) < len(supervised)):
            raise ValueError(
                f"modsel mask desync ({data_item.get('id', '')}): {len(runs)} label runs vs "
                f"{len(supervised)} supervised turns (truncated={truncated})"
            )
        for (start, end), (turn, act, mod) in zip(runs, supervised):
            if act and mod:
                continue
            sub = self._mod_ids(strings[turn])
            at = _find_sub(input_ids, sub, start, end)
            if at < 0:
                # explicit raise, not assert: `python -O` would strip an assert and let the
                # negative index below silently mask the tail of the packed sequence.
                raise ValueError(
                    f"modality span {strings[turn]!r} not found in supervised turn {turn} "
                    f"({data_item.get('id', '')})"
                )
            if act and not mod:
                for j in range(at, at + len(sub)):
                    labels[j] = IGNORE_INDEX
            elif mod and not act:
                for j in range(start, end):
                    if not (at <= j < at + len(sub)):
                        labels[j] = IGNORE_INDEX

    def video_get_item(self, data_item: dict, media_root: str = "") -> VideoChat3DataItem:
        ret = super().video_get_item(data_item, media_root)
        self._apply_modsel_masks(ret, data_item)
        return ret


class VideoChat3ModSelTokenizeFnConfig(VideoChat3MoPTokenizeFnConfig):
    model_config = ConfigDict(title="VideoChat3 MoP modality-selection dataset config for xtuner", extra="allow")

    def build(self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs):
        return VideoChat3ModSelTokenizeFunction(
            tokenizer,
            self.processor_path,
            anno_name,
            image_min_pixels=self.image_min_pixels,
            image_max_pixels=self.image_max_pixels,
            video_min_frames=self.video_min_frames,
            video_max_frames=self.video_max_frames,
            frame_min_pixels=self.frame_min_pixels,
            frame_max_pixels=self.frame_max_pixels,
            fixed_num_sampled_frames=self.fixed_num_sampled_frames,
            video_sample_fps=self.video_sample_fps,
            video_read_type=self.video_read_type,
            video_max_total_pixels=self.video_max_total_pixels,
            add_vision_id=self.add_vision_id,
            max_length=self.max_length,
            system_message=self.system_message,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
            mop_modalities=self.mop_modalities,
            num_general_probes=self.num_general_probes,
            num_specific_probes=self.num_specific_probes,
            probe_token=self.probe_token,
        )
