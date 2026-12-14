"""Create matching four-FPS color and depth videos of a ball crossing a line."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in ("rgb", "depth"):
        path = args.directory / f"{name}.mp4"
        if path.exists():
            parser.error(f"Choose a fresh directory; {path} already exists")
    for name in ("rgb", "depth"):
        path = args.directory / f"{name}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (320, 224))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open MPEG-4 writer for {path}")
        try:
            for index in range(32):
                frame = np.full((224, 320, 3), 32, np.uint8)
                cv2.line(frame, (160, 20), (160, 204), (160, 160, 160), 3)
                color = (45, 60, 225) if name == "rgb" else (230, 230, 230)
                cv2.circle(frame, (36 + index * 8, 112), 21, color, -1)
                writer.write(frame)
        finally:
            writer.release()


if __name__ == "__main__":
    main()
