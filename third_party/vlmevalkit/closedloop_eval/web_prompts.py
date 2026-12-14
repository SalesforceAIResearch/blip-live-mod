"""Exact PVQA-WEB system prompts from the P16 handoff."""
import hashlib

from vlmeval.vlm.videochat3_proactivevqa.inference_fast import SYSTEM

STRICT = (
    "3. Use </Response> only when:\n"
    "   - An event has fully concluded, OR\n"
    "   - The available information is sufficient to fully answer the question.\n"
    "   Provide a complete description at this point.\n\n"
    "Do not provide partial answers or speculate beyond the given information."
)
EARLY = (
    "3. Use </Response> as soon as the current frames support a useful factual "
    "answer to the question. Do not wait for an event to finish when the "
    "answer is already visible. Do not invent unseen details."
)
REASSESS = (
    "\n\nAt every new timestamp, reconsider the user's standing question using "
    "the current frame and recent context. If you can answer now, respond "
    "now even if you used </Silence> on earlier frames."
)
DETAIL = (
    "\n\nPut the requested visible action, object, count, or readable words in "
    "the first sentence. Avoid a general scene description, and do not "
    "infer details that cannot be seen."
)
VISIBLE = (
    "3. Use </Response> whenever you can truthfully state a visible "
    "question-relevant action, object, state, or change in one sentence. "
    "Do not wait for the whole event or a complete account."
)
MODALITY = (
    "\n\nWhen choosing the next input modality, use RGB+Depth if one stream leaves "
    "the question-relevant action or object ambiguous. Use RGB when readable "
    "text or color is needed. After viewing the next frame, reconsider whether "
    "a factual response is supported."
)

assert STRICT in SYSTEM
EARLY_REASSESS = SYSTEM.replace(STRICT, EARLY) + REASSESS
P12 = (EARLY_REASSESS + DETAIL).replace(EARLY, VISIBLE)
P16 = P12 + MODALITY
WEB_PROMPTS = {
    "original": SYSTEM,
    "early_reassess": EARLY_REASSESS,
    "joint_p12_visible_action": P12,
    "joint_p16_evidence_modality": P16,
}

assert hashlib.sha256(EARLY_REASSESS.encode()).hexdigest() == "c9436a641fce5684dbbdb9e8590d667fc46278cf34b69362f85c94a22ebe14a9"
assert hashlib.sha256(P16.encode()).hexdigest() == "05f1af4ce3944c1430e248742b317528eb19b8c990fa0b6c3abae7cfd746056a"
