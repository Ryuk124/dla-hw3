from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, root):
        self.files = sorted((Path(root) / "transcriptions").glob("*.txt"))
        if not self.files:
            raise FileNotFoundError(f"No transcriptions/*.txt in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            raise ValueError(f"Empty transcription: {path}")
        return {"id": path.stem, "text": text}
