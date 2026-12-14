"""Recover completed scorer records on restart."""
import json
from pathlib import Path


def completed_indices(path: Path, field: str) -> set[int]:
    """Resume after interruption, repairing only a truncated final JSONL line."""
    done = set()
    if not path.exists():
        return done
    with path.open('rb+') as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                print(f'removing unterminated final JSONL line at byte {offset}: {path}', flush=True)
                handle.truncate(offset)
                break
            try:
                index = int(json.loads(line)[field])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                if handle.read().strip():
                    raise ValueError(f'corrupt interior record in {path} at byte {offset}') from exc
                print(f'removing incomplete final JSONL line at byte {offset}: {path}', flush=True)
                handle.truncate(offset)
                break
            if index in done:
                raise ValueError(f'duplicate {field} {index} in {path}')
            done.add(index)
    return done
