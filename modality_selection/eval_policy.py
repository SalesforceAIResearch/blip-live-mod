"""Inference helpers for benchmarks with a restricted set of available streams."""
from __future__ import annotations

from collections.abc import Sequence
import re

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .choices import canonical_text

RGB_DEPTH_CHOICES = ('rgb', 'depth', 'rgb+depth')
MOD_SPAN = re.compile(r'\s*<mod>.*?</mod>')
MOD_DANGLING = re.compile(r'\s*<mod>[^<]*$')
MOD_VALUE = re.compile(r'<mod>\s*([a-zA-Z+]+)\s*</mod>')


def last_subsequence(sequence: Sequence[int], pattern: Sequence[int]) -> int:
    for index in range(len(sequence) - len(pattern), -1, -1):
        if list(sequence[index:index + len(pattern)]) == list(pattern):
            return index
    return -1


class LegalModalityLogitsProcessor(LogitsProcessor):
    """Constrain an open multi-token <mod> span; leave response prose untouched.

    Uses the token-prefix algorithm already validated by the StreamGaze adapter.
    Search only newly generated tokens, not previous modality spans in history.
    """
    def __init__(self, tokenizer, choices=RGB_DEPTH_CHOICES):
        self.openings = tuple(tuple(tokenizer.encode(s, add_special_tokens=False))
                              for s in ('<mod>', ' <mod>', '\n<mod>'))
        self.closing = tuple(tokenizer.encode('</mod>', add_special_tokens=False))
        self.candidates = tuple(tuple(tokenizer.encode(f'{choice}</mod>', add_special_tokens=False))
                                for choice in choices)
        if any(not tokens for tokens in self.openings + (self.closing,) + self.candidates):
            raise ValueError('empty modality-control token sequence')
        self.prompt_length = 0

    def legal_next(self, sequence):
        start = opening_length = -1
        for opening in self.openings:
            position = last_subsequence(sequence, opening)
            if position > start:
                start, opening_length = position, len(opening)
        if start < 0:
            return None
        suffix = tuple(sequence[start + opening_length:])
        if last_subsequence(suffix, self.closing) >= 0:
            return None
        active = [candidate for candidate in self.candidates
                  if candidate[:len(suffix)] == suffix and len(candidate) > len(suffix)]
        if not active:
            raise ValueError(f'generated an invalid constrained modality prefix: {suffix}')
        return tuple(dict.fromkeys(candidate[len(suffix)] for candidate in active))

    def __call__(self, input_ids, scores):
        output = scores.clone()
        for row in range(len(input_ids)):
            legal = self.legal_next(input_ids[row, self.prompt_length:].tolist())
            if legal is not None:
                output[row].fill_(float('-inf'))
                output[row, list(legal)] = scores[row, list(legal)]
        return output


def install_modality_constraint(model, tokenizer, choices=RGB_DEPTH_CHOICES):
    """Attach a constraint to this loaded instance without changing HF files."""
    constraint = LegalModalityLogitsProcessor(tokenizer, choices)
    original_generate = model.generate

    def generate(*args, **kwargs):
        input_ids = kwargs.get('input_ids', args[0] if args else None)
        if input_ids is None:
            raise ValueError('constrained generation requires input_ids')
        constraint.prompt_length = input_ids.shape[-1]
        processors = LogitsProcessorList(list(kwargs.pop('logits_processor', None) or []))
        if not any(getattr(processor, 'handles_modality', False) for processor in processors):
            processors.append(constraint)
        return original_generate(*args, logits_processor=processors, **kwargs)

    model.generate = generate
    return constraint


def selection_from(raw):
    match = MOD_VALUE.search(raw or '')
    if match is None:
        return None
    try:
        choice = canonical_text(match.group(1))
    except KeyError:
        return None
    if choice not in RGB_DEPTH_CHOICES:
        raise ValueError(f'unavailable emitted modality: {choice}')
    return choice


def strip_modality(raw):
    return MOD_DANGLING.sub('', MOD_SPAN.sub('', raw or '')).strip()


def history_with_modality(raw, choice):
    clean = strip_modality(raw)
    match = re.match(r'^(\s*</(?:Silence|Standby|Response)>)', clean)
    if match:
        return f'{match.group(1)} <mod>{choice}</mod>{clean[match.end():]}'
    return f'{clean} <mod>{choice}</mod>'.strip()


def publish_mop_routing(model, processor, counts, indices):
    if sum(counts) != len(indices):
        raise ValueError('MoP routing frame-count mismatch')
    for target in (model, getattr(model, 'model', None)):
        if target is not None:
            target.mop_eval_turn_ns = list(counts)
            target.mop_eval_turn_idxs_flat = list(indices)
            target.mop_eval_modalities_per_turn = counts[-1]
            target.mop_eval_modality_indices = list(indices[-counts[-1]:])
    processor.mop_eval_turn_ns = list(counts)
    processor.mop_eval_modalities_per_turn = counts[-1]
