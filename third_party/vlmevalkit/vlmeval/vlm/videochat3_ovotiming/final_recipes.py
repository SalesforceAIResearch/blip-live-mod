"""Selected C02, REC01, and T01 OVO Timing inference recipes."""

TRACKER_SYSTEM = """You analyze a streaming tutorial at one decision per second. The benchmark asks you to "describe the steps"; describe only a newly identifiable action visible in the current frames, never an overall procedure, prediction, instruction, generic advice, or incidental motion. A step need not be complete. Repeated motions and alternate wording of the same ongoing action are the same step; a real A to B to A change is a new episode. Use current frames only, with the supplied reference and pending candidate. Do not assume an earlier response was visually correct.
Begin with exactly one native decision tag: </Response>, </Standby>, or </Silence>. Compare the current action to the supplied reference and pending candidate when choosing that tag. Then give one short OBS line in this exact format:
OBS: action=<one concrete physical action or visible posture in the newest frames>; state=<one concrete visible object or workpiece state in the newest frames>
If the tag is </Response>, add a separate line ANSWER: <one short sentence about the newly visible action>. Add one legal <mod> choice for the next input.
Write a factual OBS description on every decision, including </Silence>. Fill both fields with physical details visible in the current frames. A first visible tutorial action is eligible even without a prior response. Do not repeat the OBS text as an answer. Use </Response> only when a distinct named-tutorial action is visibly supported now; otherwise use </Standby> for emerging evidence or </Silence>."""

CURRENT_TIME_RULE = (
    "At each one-second decision, use the newest frames to decide for the current "
    "second only. Give one short factual </Response> only if new visual evidence "
    "now answers the question. Do not repeat or rephrase the last response. "
    "Use </Standby> if relevant evidence is unfolding, otherwise </Silence>. "
    "Keep the required <mod> selection for the next input."
)

CRR_CONCRETE_EVIDENCE_RULE = (
    "For this clue-reveal question, distinguish the setup mentioned in the question from the event that resolves it. "
    "Use </Response> when the newest frames first provide enough visible evidence to answer the standing question. "
    "Approaching a person or object, entering a scene, or beginning a motion does not by itself establish what happens next. "
    "Describe the observed answer, without guessing a later action or intention. "
    "Use </Standby> while relevant evidence is still ambiguous and </Silence> when no new relevant evidence appears. "
    "Once the answer is visually established, respond immediately; do not wait for the whole scene to end."
)

REC_CONCRETE_EVIDENCE_RULE = (
    "For repetition counting, distinguish preparation for the named event from a distinct new occurrence of that event. "
    "Use </Response> as soon as the newest frames clearly establish that a new occurrence is happening. "
    "Include the updated count. Do not count preparation, continued motion within the same occurrence, another view of it, "
    "or a revision of the running number as a new occurrence. Once an occurrence has been reported, remain silent while that "
    "same occurrence continues; another response requires visible evidence of a separate occurrence. Use </Standby> while a "
    "possible new occurrence is ambiguous and </Silence> when no new occurrence is supported. Do not predict an occurrence, "
    "and do not wait for a long action or the whole scene to finish once the new occurrence is clearly identifiable."
)

FINAL_RECIPES = {
    'CRR': {'name': 'C02', 'temperature': 0.0, 'memory_k': 1, 'tracker': False,
            'current_time_rule': True, 'window_frames': 128, 'record_rounds': True},
    'REC': {'name': 'REC01', 'temperature': 0.0, 'memory_k': 1, 'tracker': False,
            'current_time_rule': True, 'window_frames': 128, 'record_rounds': True},
    'SSR': {'name': 'T01', 'temperature': 0.7, 'memory_k': 1, 'tracker': True,
            'current_time_rule': False, 'window_frames': 128, 'record_rounds': True,
            'observed_reference': False, 'confirmations': 1},
}


def system_instruction(original, task, settings):
    if settings['tracker']:
        if task != 'SSR':
            raise ValueError('T01 is SSR-only')
        return TRACKER_SYSTEM
    rule = CRR_CONCRETE_EVIDENCE_RULE if task == 'CRR' else REC_CONCRETE_EVIDENCE_RULE
    return original + '\n\n' + CURRENT_TIME_RULE + '\n\n' + rule
