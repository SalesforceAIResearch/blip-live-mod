"""Validate the input and output trees used by media extraction scripts."""
from pathlib import Path


def check_media_roots(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source directory: {source}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError(f"Use separate input and output trees: {source} and {output}")
