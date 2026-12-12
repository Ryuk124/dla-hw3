import torch
import torchaudio
from torch import nn


class MelSpectrogram(nn.Module):
    def __init__(
        self,
        sr=22050,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        n_mels=80,
        f_min=0.0,
        f_max=8000.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=1.0,
            normalized=False,
            norm="slaney",
            mel_scale="slaney",
            center=True,
            pad_mode="reflect",
        )

    def forward(self, audio):
        if audio.ndim == 3:
            audio = audio.squeeze(1)
        if audio.shape[-1] <= self.n_fft // 2:
            audio = torch.nn.functional.pad(
                audio, (0, self.n_fft // 2 + 1 - audio.shape[-1])
            )
        return self.transform(audio.float()).clamp_min(1e-5).log()
