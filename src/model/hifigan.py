import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm, weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations=(1, 3, 5)):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        weight_norm(
                            nn.Conv1d(
                                channels,
                                channels,
                                kernel_size,
                                dilation=d,
                                padding=d * (kernel_size - 1) // 2,
                            )
                        ),
                        weight_norm(
                            nn.Conv1d(
                                channels,
                                channels,
                                kernel_size,
                                padding=(kernel_size - 1) // 2,
                            )
                        ),
                    ]
                )
                for d in dilations
            ]
        )

    def forward(self, x):
        for conv1, conv2 in self.layers:
            h = conv1(F.leaky_relu(x, 0.1))
            h = conv2(F.leaky_relu(h, 0.1))
            x = x + h
        return x


class Generator(nn.Module):
    def __init__(
        self,
        n_mels=80,
        channels=512,
        rates=(8, 8, 2, 2),
        kernels=(16, 16, 4, 4),
        res_kernels=(3, 7, 11),
    ):
        super().__init__()
        if len(rates) != len(kernels):
            raise ValueError("rates and kernels must have equal lengths")
        self.pre = weight_norm(nn.Conv1d(n_mels, channels, 7, padding=3))
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for rate, kernel in zip(rates, kernels):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel,
                        stride=rate,
                        padding=(kernel - rate) // 2,
                    )
                )
            )
            channels //= 2
            self.blocks.append(
                nn.ModuleList([ResBlock(channels, k) for k in res_kernels])
            )
        self.post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):
        x = self.pre(mel)
        for up, blocks in zip(self.ups, self.blocks):
            x = up(F.leaky_relu(x, 0.1))
            x = sum(block(x) for block in blocks) / len(blocks)
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        channels = [1, 32, 128, 512, 1024, 1024]
        self.layers = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        a, b, (5, 1), stride=(3 if i < 4 else 1, 1), padding=(2, 0)
                    )
                )
                for i, (a, b) in enumerate(zip(channels, channels[1:]))
            ]
        )
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, audio):
        pad = (-audio.shape[-1]) % self.period
        if pad:
            mode = "reflect" if audio.shape[-1] > pad else "replicate"
            audio = F.pad(audio, (0, pad), mode=mode)
        x = audio.reshape(audio.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class ScaleDiscriminator(nn.Module):
    def __init__(self, spectral=False):
        super().__init__()
        norm = spectral_norm if spectral else weight_norm
        channels = [1, 128, 128, 256, 512, 1024, 1024, 1024]
        kernels = [15, 41, 41, 41, 41, 41, 5]
        strides = [1, 2, 2, 4, 4, 1, 1]
        groups = [1, 4, 16, 16, 16, 16, 1]
        self.layers = nn.ModuleList(
            [
                norm(nn.Conv1d(a, b, k, stride=s, groups=g, padding=k // 2))
                for a, b, k, s, g in zip(
                    channels, channels[1:], kernels, strides, groups
                )
            ]
        )
        self.post = norm(nn.Conv1d(1024, 1, 3, padding=1))

    def forward(self, x):
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class Discriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.periods = nn.ModuleList([PeriodDiscriminator(p) for p in periods])
        self.scales = nn.ModuleList([ScaleDiscriminator(i == 0) for i in range(3)])
        self.pool = nn.AvgPool1d(4, stride=2, padding=1)

    def forward(self, audio):
        scores, features = [], []
        for discriminator in self.periods:
            score, feature = discriminator(audio)
            scores.append(score)
            features.append(feature)
        for i, discriminator in enumerate(self.scales):
            if i:
                audio = self.pool(audio)
            score, feature = discriminator(audio)
            scores.append(score)
            features.append(feature)
        return scores, features
