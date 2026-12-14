"""Shared checkpoint-readout prompts; no model imports or sweep machinery."""
from __future__ import annotations

import os


READOUT_PROMPTS = {
    'recall': (
        'Be proactive and favor recall. Answer Yes as soon as there is any plausible '
        'visual evidence of the requested object or event, even if you are not fully '
        'confident. Otherwise answer No. Output only Yes or No.'
    ),
    'legacy': (
        "You answer binary questions about video observations. "
        "Follow the user's instructions and answer only Yes or No."
    ),
}


def resolve_readout_prompt(environment=None):
    """Return the effective ID/text for both generation and the resume manifest."""
    environment = os.environ if environment is None else environment
    prompt_id = environment.get('STREAMGAZE_READOUT_PROMPT_ID', 'recall').strip()
    text = environment.get('STREAMGAZE_READOUT_SYSTEM_PROMPT')
    if text is None:
        if prompt_id not in READOUT_PROMPTS:
            raise ValueError('custom readout prompt IDs require STREAMGAZE_READOUT_SYSTEM_PROMPT')
        text = READOUT_PROMPTS[prompt_id]
    text = text.strip()
    if not prompt_id or not text:
        raise ValueError('readout prompt ID and system text must not be empty')
    return prompt_id, text
