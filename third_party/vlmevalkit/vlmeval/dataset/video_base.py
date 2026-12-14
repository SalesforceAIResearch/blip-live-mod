"""Common annotation table for the two streaming video benchmarks."""
import pandas as pd


class VideoBaseDataset:
    def __init__(self, dataset, fps):
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.dataset_name = dataset
        self.fps = fps
        files = self.prepare_dataset(dataset)
        self.data_root, self.data_file = files["root"], files["data_file"]
        self.data = pd.read_csv(self.data_file, sep="\t")

    def __len__(self):
        return len(self.data)
