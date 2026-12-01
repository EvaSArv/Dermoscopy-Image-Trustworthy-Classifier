"""Dataset used by 03_finetune_efficientnet_b0_lesion_level.ipynb.

It lives in a .py file (not in the notebook) so that DataLoader worker processes can
import it on Windows / macOS, where workers are started with "spawn".
"""
from PIL import Image
from torch.utils.data import Dataset


class HAMDataset(Dataset):
    def __init__(self, frame, tf):
        self.paths = frame["img_path"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.labels[i]
