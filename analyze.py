import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.metrics.mos import UTMOS
from src.transforms import MelSpectrogram
from src.utils.audio import load_audio
from src.utils.plots import compare_plot


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired and not args.reference:
        parser.error("--paired requires --reference")

    torch.set_num_threads(4)
    mos = UTMOS(args.device)
    files = sorted(args.generated.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No wav files in {args.generated}")
    args.output.mkdir(parents=True, exist_ok=True)
    mel = MelSpectrogram() if args.paired else None
    rows = []
    for path in tqdm(files):
        audio = load_audio(path)
        row = {"id": path.stem, "utmos": mos(audio), "duration": audio.shape[-1] / 22050}
        if args.reference:
            real = load_audio(args.reference / path.name)
            row["original_utmos"] = mos(real)
            row["original_duration"] = real.shape[-1] / 22050
            if mel is not None:
                if audio.shape != real.shape:
                    raise ValueError(f"Different lengths for {path.name}")
                row["mel_l1"] = F.l1_loss(mel(audio), mel(real)).item()
            if not rows:
                compare_plot(real, audio, args.output / "comparison.png")
        rows.append(row)

    with (args.output / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    summary = {"count": len(rows)}
    for key in rows[0]:
        if key == "id":
            continue
        values = [row[key] for row in rows]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    result = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
