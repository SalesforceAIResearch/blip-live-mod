"""Teacher-forced answer likelihood for ProMM modality supervision."""
import math
import os
import torch
from blip_live_mod.engine import SYSTEM
from modality_selection.choices import contribution_configs

MOD = {"rgb": ("ego_timeqa", 0), "depth": ("ego_timeqa_depth", 1), "foveated": ("ego_timeqa_foveated", 2)}
MOP_CONFIGS = contribution_configs()
NATIVE_FPS = 4
FRAME_MAX_PIXELS = 100352   # keep each modality at ~RGB resolution ([128,784] area)


def turn_frame_url(clip, modality, turn):
    idx = turn * NATIVE_FPS + 1 + NATIVE_FPS // 2      # middle frame of the 1-second window
    p = os.path.join(os.environ["BLIP_EGO_FRAMES"], MOD[modality][0], clip, f"{idx:08d}.jpg")
    return "file://" + p if os.path.exists(p) else None


# ------------------------------- model -------------------------------
def load(model_path, device="auto"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
    options = {}
    attention = "flash_attention_2"
    if device == "cpu":
        attention = "sdpa"
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        config.vision_config.attn_impl = attention
        options["config"] = config
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype="auto", device_map=device,
        attn_implementation=attention, trust_remote_code=True, **options).eval()
    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return dict(model=model, proc=proc, patch=proc.image_processor.patch_size)


def set_mop_eval(m, mod_idxs):
    n = len(mod_idxs)
    for t in [m["model"], getattr(m["model"], "model", None)]:
        if t is not None:
            t.mop_eval_modalities_per_turn = n
            t.mop_eval_modality_indices = list(mod_idxs)
    m["proc"].mop_eval_modalities_per_turn = n


def _img_items(urls):
    return [{"type": "image", "image": u, "min_pixels": 28 * 28, "max_pixels": FRAME_MAX_PIXELS} for u in urls]


ANS_PREFIX = "</Response> "   # condition on "responding" so the proactive model actually answers


@torch.no_grad()
def _answer_seqprob(m, messages, answer, prefix=ANS_PREFIX):
    """Geometric-mean per-token probability of `answer`, teacher-forced after `prefix` (prefix conditions but
    is NOT scored). Appends prefix+answer token ids directly (robust to boundary merges)."""
    from qwen_vl_utils import process_vision_info
    proc = m["proc"]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos, _ = process_vision_info(messages, image_patch_size=m["patch"], return_video_kwargs=True)
    inputs = proc(text=text, images=images, videos=videos, return_tensors="pt").to(m["model"].device)
    pre_ids = proc.tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
    ans_ids = proc.tokenizer.encode(answer, add_special_tokens=False)
    if not ans_ids:
        return float("nan")
    add = torch.tensor([pre_ids + ans_ids], device=inputs.input_ids.device)
    inputs["input_ids"] = torch.cat([inputs.input_ids, add], dim=1)
    inputs["attention_mask"] = torch.cat([inputs.attention_mask, torch.ones_like(add)], dim=1)
    inputs = inputs.to(m["model"].dtype)
    logits = m["model"](**inputs).logits[0].float()      # (S, V)
    S, L = logits.shape[0], len(ans_ids)                 # score ONLY the answer tokens (last L)
    lp = 0.0
    for j in range(L):
        pos = S - L + j
        lp += torch.log_softmax(logits[pos - 1], dim=-1)[ans_ids[j]].item()
    return math.exp(lp / L)


def contrib_seqprob(m, query, answer, turn, clip, mods, mod_idxs, is_mop, K):
    """P(GT answer | responding, modality window) — the visual-conditioned term of the contribution score.
    Uses the proactive SYSTEM + a "</Response> " prefix so the (proactive) model produces the answer."""
    if is_mop:
        set_mop_eval(m, mod_idxs)
    win = build_window(clip, mods, turn, K)
    if win is None:
        return float("nan")
    content = win + [{"type": "text", "text": f'Question: "{query}"'}]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    return _answer_seqprob(m, messages, answer)


def build_window(clip, mods, turn, K):
    """Content for a fixed K-turn window ending at `turn`, SAME modality as the line.
    Grouped by turn: for each window turn w -> time-tag text then its N modality frames (so the MoP image
    path groups each turn's N frames into one probe block; mop_eval_modalities_per_turn=N). Returns None if
    any frame is missing."""
    W = list(range(max(0, turn - K + 1), turn + 1))
    parts = []
    for w in W:
        parts.append({"type": "text", "text": f"<{w}s-{w + 1}s>"})
        for mdl in mods:
            u = turn_frame_url(clip, mdl, w)
            if u is None:
                return None
            parts += _img_items([u])
    return parts
