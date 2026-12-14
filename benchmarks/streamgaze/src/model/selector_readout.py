"""StreamGaze modality selection with sparse prefix policy and binary readout.

The selector runs at uniformly sampled prefix timestamps, then at 1 Hz from
ten seconds before the first checkpoint.  Each checkpoint answer is generated
from a read-only copy of the selected visual window using StreamGaze's explicit
Yes/No contract; the readout never enters or changes the policy conversation.
"""
from __future__ import annotations

import os
import re

from model.readout_prompt import resolve_readout_prompt

from model.streaming_policy import (
    LEGAL_MODALITIES,
    StreamingPolicy,
    extract_streamgaze_question,
    response_tag_to_yes_no,
    uniform_round_indices,
)


_TIME_TAG_RE = re.compile(r"<[^<>\n]*s-[^<>\n]*s>")
_YES_NO_RE = re.compile(r"\b(yes|no)\b", flags=re.IGNORECASE)


class SelectorReadout(StreamingPolicy):
    """Hybrid v2: real sparse policy prefix and isolated checkpoint QA."""

    TRACE_PROTOCOL = "sparse_policy_prefix_then_closed_loop_with_binary_readout"
    WARMUP_MODE = "sparse_closed_loop"

    def __init__(self):
        super().__init__()
        self._readout_max_tokens = int(
            os.environ.get("STREAMGAZE_READOUT_MAX_TOKENS", "8")
        )
        if self._readout_max_tokens < 1:
            raise ValueError("STREAMGAZE_READOUT_MAX_TOKENS must be >= 1")
        self._readout_prompt_id, self._readout_system = resolve_readout_prompt()
        print(
            "StreamGaze checkpoint readout: isolated explicit Yes/No, greedy decoding "
            f"prompt_id={self._readout_prompt_id!r} system={self._readout_system!r}",
            flush=True,
        )

    def name(self):
        return "BLIP-Live-MoD-Readout"

    def _warm_start_rgb(self, active: dict) -> None:
        """Run genuine policy steps at uniformly sampled prefix timestamps."""
        round_indices = uniform_round_indices(
            active["policy_start_round"], self._warmup_frames
        )
        active["warmup_frame_rounds"] = round_indices
        active["warmup_generation"] = 0
        active["warmup_raw"] = "</Silence>"
        active["warmup_emitted"] = "rgb"
        if not round_indices:
            return

        raw = "</Silence>"
        for round_index in round_indices:
            raw = self.step(
                active["extractor"].get_frame_at_round(round_index),
                round_idx=round_index,
            )
        active["raw"] = raw
        active["warmup_raw"] = raw
        active["warmup_emitted"] = (
            self._next if self._next in LEGAL_MODALITIES else "rgb"
        )
        active["warmup_generation"] = len(round_indices)
        print(
            "StreamGaze sparse policy prefix: "
            f"steps={len(round_indices)} through_round={active['policy_start_round']} "
            f"next={active['warmup_emitted']}",
            flush=True,
        )

    def _readout_messages(self, inp: str) -> tuple[list[dict], int]:
        """Flatten the current selected window and remove proactive replies."""
        content: list[dict] = []
        observation_turns = 0
        for message in self._session._messages:
            if message.get("role") != "user":
                continue
            saw_image = False
            time_tag = None
            for item in message.get("content", []):
                if item.get("type") == "image":
                    content.append(dict(item))
                    saw_image = True
                elif item.get("type") == "text":
                    matches = _TIME_TAG_RE.findall(item.get("text", ""))
                    if matches:
                        time_tag = matches[-1]
            if saw_image:
                observation_turns += 1
                if time_tag:
                    content.append({"type": "text", "text": time_tag})

        question = extract_streamgaze_question(inp)
        readout_prompt = (
            f"Question: {question}\n\n"
            'If you have already seen the requested object/event, answer "Yes".\n'
            'If you have not seen it yet, answer "No".\n\n'
            'Answer only with "Yes" or "No".'
        )
        content.append({"type": "text", "text": readout_prompt})
        return [
            {
                "role": "system",
                "content": self._session._text_only(self._readout_system),
            },
            {"role": "user", "content": content},
        ], observation_turns

    def _checkpoint_answer(self, inp: str, final_raw: str, active: dict):
        del active
        # The live policy routing already describes the images retained by the
        # session window.  Re-publish it before the independent readout call.
        self._set_window_routing()
        messages, observation_turns = self._readout_messages(inp)
        expected_turns = len(self._fed[-self.max_rounds :])
        if observation_turns != expected_turns:
            raise RuntimeError(
                "checkpoint readout/session routing mismatch: "
                f"observations={observation_turns}, routing={expected_turns}"
            )
        raw = self._engine.infer(
            messages,
            max_tokens=self._readout_max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
        )
        match = _YES_NO_RE.search(raw or "")
        valid = match is not None
        answer = (
            match.group(1).capitalize()
            if match is not None
            else response_tag_to_yes_no(final_raw)
        )
        print(
            f"StreamGaze checkpoint readout: {answer} "
            f"| valid={valid} observations={observation_turns} raw={raw!r}",
            flush=True,
        )
        return answer, {
            "policy_final_raw": final_raw,
            "readout_raw": raw,
            "readout_valid": valid,
            "readout_response": answer,
            "readout_observation_turns": observation_turns,
            "readout_prompt_id": self._readout_prompt_id,
            "readout_system_prompt": self._readout_system,
        }
