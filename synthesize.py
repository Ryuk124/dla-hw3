from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from tqdm import tqdm

from src.model.acoustic import AcousticModel
from src.transforms import MelSpectrogram
from src.utils.audio import load_audio, load_generator, save_audio


@torch.inference_mode()
def synthesize_text(text, acoustic, generator, sample_rate=22050):
    chunks = acoustic(text)
    audios = []
    for i, mel in enumerate(chunks):
        if i:
            audios.append(torch.zeros(1, 1, int(0.15 * sample_rate), device=mel.device))
        audios.append(generator(mel))
    return torch.cat(audios, dim=-1)[0]


@torch.inference_mode()
def resynthesize(audio, generator, mel):
    return generator(mel(audio.unsqueeze(0)))[0, :, : audio.shape[-1]]


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    torch.manual_seed(config.seed)
    torch.set_num_threads(4)
    device = torch.device(config.device)
    generator, training_config = load_generator(config.checkpoint, device)
    sr = training_config["mel"]["sr"]
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if config.text is not None and config.input_audio is not None:
        raise ValueError("Use either text or input_audio")
    if config.input_audio is not None:
        path = Path(config.input_audio)
        files = [path] if path.is_file() else sorted(path.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"No wav files in {path}")
        mel = MelSpectrogram(**training_config["mel"]).to(device)
        for path in tqdm(files):
            audio = load_audio(path, sr).to(device)
            fake = resynthesize(audio, generator, mel)
            save_audio(output / f"{path.stem}.wav", fake, sr)
        return
    expected_mel = dict(
        sr=22050,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
        n_mels=80,
        f_min=0.0,
        f_max=8000.0,
    )
    if training_config["mel"] != expected_mel:
        raise ValueError("Checkpoint mel settings do not match the acoustic model")
    acoustic = AcousticModel(str(device), config.acoustic_dir)
    items = (
        [{"id": "prompt", "text": config.text}]
        if config.text is not None
        else instantiate(config.datasets)
    )
    for item in tqdm(items):
        audio = synthesize_text(item["text"], acoustic, generator, sr)
        save_audio(output / f"{item['id']}.wav", audio, sr)


if __name__ == "__main__":
    main()
