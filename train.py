import random

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from src.datasets import LJSpeechDataset
from src.datasets.collate import collate_fn
from src.model import Discriminator
from src.trainer import Trainer


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan")
def main(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device(config.device)
    dataset_args = dict(config.datasets)
    train_data = LJSpeechDataset(**dataset_args, split="train")
    val_data = LJSpeechDataset(**dataset_args, split="val")
    dataset_args["segment_size"] = None
    dataset_args["limit"] = 1
    sample_data = LJSpeechDataset(**dataset_args, split="val")
    loaders = {
        "train": DataLoader(
            train_data,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=collate_fn,
            drop_last=True,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
        ),
        "val": DataLoader(
            val_data,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=collate_fn,
        ),
        "sample": DataLoader(sample_data, batch_size=1),
    }
    if not len(loaders["train"]):
        raise ValueError("Training set is smaller than batch_size")
    generator = instantiate(config.model).to(device)
    discriminator = Discriminator().to(device)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    trainer = Trainer(generator, discriminator, loaders, config, device)
    trainer.train()


if __name__ == "__main__":
    main()
