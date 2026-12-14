"""Publish completed JSONL annotations under a new filename."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def new_jsonl(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
                            delete=False) as output:
        try:
            yield output
            output.flush()
            os.link(output.name, path)
        finally:
            Path(output.name).unlink(missing_ok=True)
