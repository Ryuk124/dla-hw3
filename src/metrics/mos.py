import torch


class UTMOS:
    def __init__(self, device="cuda"):
        torch.hub.set_dir(".cache/torch/hub")
        self.model = (
            torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            )
            .to(device)
            .eval()
        )
        self.device = device

    @torch.inference_mode()
    def __call__(self, audio, sample_rate=22050):
        return self.model(audio.to(self.device), sample_rate).mean().item()
