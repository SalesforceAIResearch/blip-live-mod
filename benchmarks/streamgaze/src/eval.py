"""Run the proactive StreamGaze benchmark with a VideoChat3-family adapter."""

import argparse
import os

from benchmark.StreamingBenchRemind_StreamGaze import StreamingBenchRemind_StreamGaze
from utils.data_execution import load_data


MODELS = (
    "SelectorReadout",
    "FixedReadout",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--video_root", required=True)
    parser.add_argument("--model_name", required=True, choices=MODELS)
    parser.add_argument("--benchmark_name", default="StreamingBenchRemind_StreamGaze",
                        choices=("StreamingBenchRemind_StreamGaze",))
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--use_gaze_instruction", action="store_true")
    parser.add_argument("--gaze_viz_video_root")
    parser.add_argument("--foveated_video_root")
    args = parser.parse_args()

    if args.foveated_video_root:
        os.environ["STREAMGAZE_FOVEATED_VIDEO_ROOT"] = args.foveated_video_root
    video_root = args.gaze_viz_video_root if args.use_gaze_instruction and args.gaze_viz_video_root else args.video_root
    data = load_data(args.data_file)
    benchmark = StreamingBenchRemind_StreamGaze(data, video_root, args.use_gaze_instruction)
    if args.model_name == "SelectorReadout":
        from model.selector_readout import SelectorReadout
        model = SelectorReadout()
    else:
        from model.fixed_readout import FixedReadout
        model = FixedReadout()
    benchmark.eval(data, model, args.output_file)


if __name__ == "__main__":
    main()
