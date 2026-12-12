import os
import re

import inflect
import torch

_numbers = inflect.engine()


def expand_numbers(text):
    def spell(match):
        value = match.group()
        if (
            len(value) == 4
            and value.isdigit()
            and 1100 <= int(value) <= 1999
            and not value.endswith("00")
        ):
            return _numbers.number_to_words(value, group=2, zero="oh").replace(",", "")
        return _numbers.number_to_words(value, andword="", comma="")

    return re.sub(r"\b[0-9]+(?:\.[0-9]+)?\b", spell, text)


class AcousticModel:
    def __init__(self, device="cuda", savedir="saved/acoustic"):
        os.environ.setdefault("HF_HOME", os.path.abspath(".cache/huggingface"))
        from speechbrain.inference.TTS import Tacotron2

        self.device = device
        self.model = Tacotron2.from_hparams(
            source="speechbrain/tts-tacotron2-ljspeech",
            savedir=savedir,
            run_opts={"device": device},
        )
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, text):
        text = expand_numbers(" ".join(text.split()))
        if not text:
            raise ValueError("Text is empty")
        chunks = []
        for sentence in re.split(r"(?<=[.!?;])\s+", text):
            words = sentence.split()
            for start in range(0, len(words), 20):
                chunk = " ".join(words[start : start + 20])
                if chunk[-1] not in ".!?":
                    chunk = chunk.rstrip(",;:") + "."
                chunks.append(chunk)
        mels = []
        for chunk in chunks:
            mel, lengths, _ = self.model.encode_text(chunk)
            length = int(lengths[0])
            if length >= 1000:
                raise RuntimeError(
                    "Tacotron2 reached its length limit; use a shorter sentence"
                )
            mels.append(mel[..., :length])
        return mels
