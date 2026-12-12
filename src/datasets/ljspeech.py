import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.utils.audio import load_audio


class LJSpeechDataset(Dataset):
    def __init__(
        self, root, split="train", segment_size=8192, val_size=100, seed=42, limit=None
    ):
        self.root = Path(root)
        self.segment_size = segment_size
        self.split = split
        self.items = []
        for line in (self.root / "metadata.csv").read_text().splitlines():
            parts = line.split("|")
            self.items.append((parts[0], parts[-1]))
        random.Random(seed).shuffle(self.items)
        if not 0 < val_size < len(self.items):
            raise ValueError("val_size must leave nonempty train and validation splits")
        self.items = (
            self.items[val_size:] if split == "train" else self.items[:val_size]
        )
        if limit is not None:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name, text = self.items[index]
        audio = load_audio(self.root / "wavs" / f"{name}.wav")
        if self.segment_size is not None:
            size = self.segment_size
            if audio.shape[-1] < size:
                audio = F.pad(audio, (0, size - audio.shape[-1]))
            start = (
                random.randint(0, audio.shape[-1] - size)
                if self.split == "train"
                else 0
            )
            audio = audio[:, start : start + size]
        return {"audio": audio, "id": name, "text": text}
