from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.transforms import MelSpectrogram


def compare_plot(real, fake, path):
    plt.switch_backend("Agg")
    mel = MelSpectrogram()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for i, (name, audio) in enumerate([("original", real), ("generated", fake)]):
        audio = audio.squeeze().float().cpu()
        axes[0, i].plot(
            torch.arange(audio.numel()).numpy() / 22050, audio.numpy(), linewidth=0.4
        )
        axes[0, i].set_title(name)
        axes[0, i].set_xlabel("seconds")
        spec = mel(audio).detach().numpy()
        axes[1, i].imshow(spec, origin="lower", aspect="auto", vmin=-11.5, vmax=2)
        axes[1, i].set_xlabel("frames")
        axes[1, i].set_ylabel("mel bins")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
