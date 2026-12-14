"""Causal observation parser and episode controller for T01--T04."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

OBS = re.compile(r'^(</Response>|</Standby>|</Silence>)\s*OBS:\s*action=(.*?); state=(.*?)(?:\s*ANSWER:\s*(.*?))?\s*$', re.I | re.S)


def parse_observation(clean: str):
    match = OBS.fullmatch(clean.strip())
    if not match:
        return None
    tag, action, state, body = match.groups()
    action, state, body = [' '.join((value.splitlines() or [''])[0].split('<', 1)[0].split(' (OBS:', 1)[0].split())[:160]
                           for value in (action, state, body or '')]
    if not action or not state or (tag == '</Response>' and not body):
        return None
    return {'action': action, 'state': state, 'native': tag, 'body': body,
            'reference': 'new' if tag == '</Response>' else 'uncertain' if tag == '</Standby>' else 'same'}


def _similar(a: str, b: str) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    if a == b:
        return True
    words = lambda s: set(re.findall(r'[a-z0-9]+', s)) - {'a', 'an', 'the', 'to', 'and', 'of', 'in', 'on'}
    left, right = words(a), words(b)
    overlap = len(left & right) / len(left | right) if left | right else 0
    return SequenceMatcher(None, a, b).ratio() >= 0.72 or overlap >= 0.65


def same_observation(a: dict, b: dict) -> bool:
    if not _similar(a['action'], b['action']):
        return False
    if a['state'].lower() == 'none' or b['state'].lower() == 'none':
        return True
    return _similar(a['state'], b['state'])


@dataclass
class Tracker:
    observed_reference: bool
    confirmations: int
    accepted: str | None = None
    pending: dict | None = None
    last_emitted: str | None = None
    observed: dict | None = None
    episode: int = 0
    reported_episode: int | None = None

    def prompt(self):
        reference = self.accepted if self.observed_reference else self.last_emitted
        return (f'Reference ({"accepted observed action/state" if self.observed_reference else "last emitted response"}): {reference or "No prior reported step"}\n'
                f'Pending candidate: {self.pending["action"] if self.pending else "No candidate awaiting confirmation"}')

    def decide(self, parsed, time: float):
        before = {'accepted': self.accepted, 'pending': self.pending.copy() if self.pending else None,
                  'last_emitted': self.last_emitted, 'episode': self.episode}
        if parsed is None:
            self.pending = None
            return {'emit': None, 'reason': 'parse_failure', 'before': before}
        action, state, native = parsed['action'], parsed['state'], parsed['native']
        if action.lower() == 'none':
            self.pending = None
            return {'emit': None, 'reason': 'no_visible_action', 'before': before}
        current = {'action': action, 'state': state}
        if self.observed is None or not same_observation(current, self.observed):
            self.episode += 1
        self.observed = current
        if self.observed_reference:
            self.accepted = f'{action}; {state}'
        if self.pending is not None:
            if same_observation(current, self.pending):
                if native != '</Response>':
                    self.pending = None
                    return {'emit': None, 'reason': 'native_nonresponse', 'before': before}
                self.pending['support'] += 1
                candidate = self.pending.copy()
                if candidate['support'] >= self.confirmations:
                    self.pending = None
                    self.reported_episode = self.episode
                    response = parsed['body']
                    self.last_emitted = response
                    return {'emit': response, 'reason': 'emitted', 'before': before,
                            'candidate': candidate, 'emitted_at': time}
                return {'emit': None, 'reason': 'await_confirmation', 'before': before,
                        'candidate': candidate}
            self.pending = None
        if native != '</Response>':
            return {'emit': None, 'reason': 'native_nonresponse', 'before': before}
        if self.reported_episode == self.episode:
            return {'emit': None, 'reason': 'same_episode', 'before': before}
        self.pending = {'action': action, 'state': state, 'first_supported': time,
                        'support': 1, 'episode': self.episode}
        candidate = self.pending.copy()
        if self.confirmations > 1:
            return {'emit': None, 'reason': 'await_confirmation', 'before': before,
                    'candidate': candidate}
        self.pending = None
        self.reported_episode = self.episode
        self.last_emitted = parsed['body']
        return {'emit': parsed['body'], 'reason': 'emitted', 'before': before,
                'candidate': candidate, 'emitted_at': time}
