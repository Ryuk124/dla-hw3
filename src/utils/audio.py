from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def load_audio(path, sample_rate=22050):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
    if sr != sample_rate:
        audio = torchaudio.functional.resample(audio, sr, sample_rate)
    if audio.shape[-1] == 0:
        raise ValueError(f"Empty audio: {path}")
    if not torch.isfinite(audio).all():
        raise ValueError(f"Non-finite audio: {path}")
    return audio


def save_audio(path, audio, sample_rate=22050):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        audio.detach().cpu().squeeze().clamp(-1, 1).numpy(),
        sample_rate,
        subtype="PCM_16",
    )


def load_generator(checkpoint, device):
    from src.model import Generator

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model_config = dict(config["model"])
    model_config.pop("_target_", None)
    model = Generator(**model_config).to(device)
    model.load_state_dict(state["generator"])
    return model.eval(), config
