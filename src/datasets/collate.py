import torch


def collate_fn(items):
    return {
        "audio": torch.stack([x["audio"] for x in items]),
        "id": [x["id"] for x in items],
        "text": [x["text"] for x in items],
    }
