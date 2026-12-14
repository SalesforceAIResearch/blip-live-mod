"""MoP tokenize function for VideoChat3 (multi-modality: rgb/depth/gaze).

Data-driven MoP: each sample carries per-video `mop_modality_ids` and `mop_example_ids`, and the
text has one `<PROBE_CONTEXT>` marker per EXAMPLE (placed after that example's videos). An
"example" groups videos of the same moment across modalities:
  * VisCoP multimodal clip -> 1 example with rgb/depth/gaze -> one `<PROBE_CONTEXT>` -> Kg+Ks*3 probes.
  * proactive streaming turn -> each turn is its own example (rgb only) -> Kg+Ks*1=16 probes per turn.
The k-th `<PROBE_CONTEXT>` (in text order) corresponds to example k. Probe tokens live in the user
turn (masked in labels). Dynamic per-modality pixel cap divides by the max #modalities in any single
example (simultaneous), not by the total #videos.

Everything else (frame sampling, 16x compression, `<VIDEO_CONTEXT>` handling) is inherited.
"""
from collections import defaultdict

from pydantic import ConfigDict

from xtuner.v1.data_proto.messages import ChatMessages
from xtuner.v1.utils import get_logger

from ..data_item import VideoChat3DataItem, CacheItem
from .videochat3_tokenize_fn import VideoChat3TokenizeFunction, VideoChat3TokenizeFnConfig

logger = get_logger()

PROBE_TOKEN = "<probe>"
PROBE_CONTEXT = "<PROBE_CONTEXT>"


class VideoChat3MoPTokenizeFunction(VideoChat3TokenizeFunction):
    def __init__(self, *args, mop_modalities=("rgb", "depth", "gaze"),
                 num_general_probes: int = 8, num_specific_probes: int = 8,
                 probe_token: str = PROBE_TOKEN, **kwargs):
        super().__init__(*args, **kwargs)
        self.mop_modalities = list(mop_modalities)
        self.num_general_probes = num_general_probes
        self.num_specific_probes = num_specific_probes
        self.probe_token = probe_token
        self.probe_token_id = self.tokenizer.convert_tokens_to_ids(probe_token)
        self._base_video_max_total_pixels = self.video_max_total_pixels
        self._cur_mop_modality_ids = None
        self._cur_mop_example_ids = None
        self._hash_str = self._hash_str + f"_mopEx{self.mop_modalities}_{num_general_probes}_{num_specific_probes}_{probe_token}"

    # ---- per-example bookkeeping ----
    def _set_cur_mop(self, data_item: dict):
        n = len(self._video_path)
        mids = data_item.get("mop_modality_ids") or list(range(n))
        eids = data_item.get("mop_example_ids")
        if eids is None:
            eids = [0] * n  # default: all videos are one example (VisCoP-style)
        self._cur_mop_modality_ids = [int(x) for x in mids]
        self._cur_mop_example_ids = [int(x) for x in eids]

    def _example_order(self):
        return sorted(set(self._cur_mop_example_ids))

    def _mods_in_example(self, e):
        return len(set(m for m, x in zip(self._cur_mop_modality_ids, self._cur_mop_example_ids) if x == e))

    def _max_mods_per_example(self) -> int:
        if not self._cur_mop_example_ids:
            return 1
        return max((self._mods_in_example(e) for e in self._example_order()), default=1)

    def _expected_probe_tokens(self) -> int:
        return sum(self.num_general_probes + self.num_specific_probes * self._mods_in_example(e)
                   for e in self._example_order())

    def _apply_dynamic_cap(self):
        n = max(1, self._max_mods_per_example())
        cap = int(self._base_video_max_total_pixels / n)
        self.video_max_total_pixels = cap
        self.video_processor.video_max_total_pixels = cap

    def _replace_video_token(self, messages: ChatMessages, video_grid_thw, add_vision_id: bool = False):
        super()._replace_video_token(messages, video_grid_thw, add_vision_id=add_vision_id)
        # one probe block per example, in ascending example order == text order of <PROBE_CONTEXT>
        blocks = [
            self.probe_token * (self.num_general_probes + self.num_specific_probes * self._mods_in_example(e))
            for e in self._example_order()
        ]
        it = iter(blocks)
        for msg in messages.messages:
            if msg.role == "user" and isinstance(msg.content, list):
                for c in msg.content:
                    if c.type == "text":
                        while PROBE_CONTEXT in c.text:
                            c.text = c.text.replace(PROBE_CONTEXT, next(it), 1)

    def calc_num_tokens_video_get_item(self, data_item: dict) -> CacheItem:
        self._set_cur_mop(data_item)
        self._apply_dynamic_cap()
        ret = super().calc_num_tokens_video_get_item(data_item)
        # Discard over-long samples at cache-build. If a sample is truncated to max_length, the
        # surviving <probe> tokens no longer match the prober's routing (built from the FULL
        # mop_example_ids/grid), which fails the tokenizer's consistency assert (-> "fake data") or,
        # worse, the model's `n_probe == probe_features` assert (-> fatal crash). Dropping these
        # (only ~0.6% of samples at 20480) is clean and keeps every non-truncated stream intact.
        if ret.get("num_tokens", 0) >= self.max_length:
            return {"num_tokens": 0}  # type: ignore
        return ret

    def video_get_item(self, data_item: dict, media_root: str = "") -> VideoChat3DataItem:
        self._set_cur_mop(data_item)
        self._apply_dynamic_cap()
        ret = super().video_get_item(data_item, media_root)
        ret["mop_modality_ids"] = self._cur_mop_modality_ids
        ret["mop_example_ids"] = self._cur_mop_example_ids
        n_probe = sum(1 for t in ret["input_ids"] if t == self.probe_token_id)
        expected = self._expected_probe_tokens()
        assert n_probe == expected, f"probe tokens {n_probe} != expected {expected} ({data_item.get('id','')})"
        return ret


class VideoChat3MoPTokenizeFnConfig(VideoChat3TokenizeFnConfig):
    model_config = ConfigDict(title="VideoChat3 MoP dataset config for xtuner", extra="allow")
    mop_modalities: list = ["rgb", "depth", "gaze"]
    num_general_probes: int = 8
    num_specific_probes: int = 8
    probe_token: str = PROBE_TOKEN

    def build(self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs):
        return VideoChat3MoPTokenizeFunction(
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
