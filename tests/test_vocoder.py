import torch

from src.datasets import CustomDirDataset
from src.loss import discriminator_loss, feature_matching_loss, generator_loss
from src.model import Discriminator, Generator
from src.transforms import MelSpectrogram
from src.utils.audio import load_generator

torch.set_num_threads(2)


def test_generator_length_and_gradients():
    generator = Generator(channels=32)
    mel = torch.randn(2, 80, 5, requires_grad=True)
    audio = generator(mel)
    assert audio.shape == (2, 1, 1280)
    assert audio.abs().max() <= 1
    audio.square().mean().backward()
    assert mel.grad.abs().sum() > 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in generator.parameters()
    )


def test_mel_matches_acoustic_preprocessing():
    from speechbrain.lobes.models.FastSpeech2 import mel_spectogram

    audio = torch.randn(8192) * 0.1
    expected, _ = mel_spectogram(
        sample_rate=22050,
        hop_length=256,
        win_length=1024,
        n_fft=1024,
        n_mels=80,
        f_min=0,
        f_max=8000,
        power=1.0,
        normalized=False,
        min_max_energy_norm=False,
        norm="slaney",
        mel_scale="slaney",
        compression=True,
        audio=audio,
    )
    torch.testing.assert_close(MelSpectrogram()(audio), expected)
    assert torch.isfinite(MelSpectrogram()(torch.zeros(20))).all()


def test_all_discriminators_and_losses():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    discriminator = Discriminator().to(device)
    real = torch.randn(1, 1, 1024, device=device)
    fake = torch.randn_like(real, requires_grad=True)
    real_scores, real_features = discriminator(real)
    fake_scores, fake_features = discriminator(fake)
    assert len(real_scores) == len(fake_scores) == 8
    loss_d = discriminator_loss(real_scores, fake_scores)
    assert loss_d.ndim == 0 and torch.isfinite(loss_d)
    loss_d.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in discriminator.parameters()
    )
    discriminator.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    with torch.no_grad():
        _, real_features = discriminator(real)
    fake_scores, fake_features = discriminator(fake)
    loss_g = generator_loss(fake_scores) + 2 * feature_matching_loss(
        real_features, fake_features
    )
    loss_g.backward()
    assert torch.isfinite(fake.grad).all() and fake.grad.abs().sum() > 0


def test_dataset_preserves_ids(tmp_path):
    folder = tmp_path / "transcriptions"
    folder.mkdir()
    (folder / "002-sample.txt").write_text("hello")
    item = CustomDirDataset(tmp_path)[0]
    assert item == {"id": "002-sample", "text": "hello"}


def test_checkpoint_roundtrip(tmp_path):
    generator = Generator(channels=32).eval()
    path = tmp_path / "model.pt"
    torch.save(
        {"generator": generator.state_dict(), "config": {"model": {"channels": 32}}},
        path,
    )
    loaded, _ = load_generator(path, "cpu")
    x = torch.randn(1, 80, 4)
    with torch.no_grad():
        torch.testing.assert_close(generator(x), loaded(x))
