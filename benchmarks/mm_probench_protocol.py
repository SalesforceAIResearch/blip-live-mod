"""Causal observation times and response states for MM-ProBench."""
import math
import re

HORIZON = 30
TAG = re.compile(r'^\s*</(Response|Silence|Standby)>')
MOD = re.compile(r'\s*<mod>.*?</mod>')

def observation_seconds(query_time, duration, horizon=HORIZON):
    """Sample each second's center, matching the source annotation convention."""
    if not math.isfinite(query_time) or not 0 <= query_time < duration or horizon <= 0:
        raise ValueError('invalid query time, horizon, or duration')
    start = max(0, math.ceil(query_time - .5))
    stop = min(query_time + horizon, duration)
    return [s for s in range(start, math.ceil(stop)) if s + .5 < duration and s + .5 <= stop]


def classify(raw):
    clean = MOD.sub('', raw).strip()
    match = TAG.match(clean)
    # Untagged nonempty prose is an actual attempted response, not free silence.
    return dict(state=match.group(1) if match else 'invalid',
                fire=(match.group(1) == 'Response') if match else bool(clean),
                text=clean[match.end():].strip() if match else clean)
