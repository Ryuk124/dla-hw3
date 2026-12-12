import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim import AdamW
from tqdm import tqdm

from src.logger import WandBWriter
from src.loss import discriminator_loss, feature_matching_loss, generator_loss
from src.transforms import MelSpectrogram
from src.utils.audio import save_audio


class Trainer:
    def __init__(self, generator, discriminator, loaders, config, device):
        self.generator = generator
        self.discriminator = discriminator
        self.loaders = loaders
        self.config = config
        self.device = device
        self.mel = MelSpectrogram(**config.mel).to(device)
        self.opt_g = AdamW(generator.parameters(), **config.optimizer)
        self.opt_d = AdamW(discriminator.parameters(), **config.optimizer)
        self.sched_g = torch.optim.lr_scheduler.ExponentialLR(
            self.opt_g, config.lr_decay
        )
        self.sched_d = torch.optim.lr_scheduler.ExponentialLR(
            self.opt_d, config.lr_decay
        )
        self.amp = bool(config.trainer.amp and device.type == "cuda")
        self.step = 0
        self.epoch = 0
        self.best_mel = float("inf")
        self.run_id = None
        self.save_dir = Path(config.trainer.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if config.trainer.resume:
            self.resume(config.trainer.resume)
        elif (self.save_dir / "config.yaml").exists():
            raise FileExistsError(
                "Run exists. Set trainer.resume or use a new trainer.save_dir"
            )
        OmegaConf.save(config, self.save_dir / "config.yaml")
        self.writer = WandBWriter(
            OmegaConf.to_container(config, resolve=True), self.save_dir, self.run_id
        )
        self.run_id = self.writer.run.id

    def resume(self, path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.generator.load_state_dict(state["generator"])
        self.discriminator.load_state_dict(state["discriminator"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.sched_g.load_state_dict(state["sched_g"])
        self.sched_d.load_state_dict(state["sched_d"])
        self.step = state["step"]
        self.epoch = state["epoch"]
        self.best_mel = state["best_mel"]
        self.run_id = state["run_id"]
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.set_rng_state(state["torch_state"].cpu())
        if self.device.type == "cuda" and state["cuda_state"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_state"]])

    def save(self, name="last.pt", full=True):
        state = {
            "generator": self.generator.state_dict(),
            "step": self.step,
            "config": OmegaConf.to_container(self.config, resolve=True),
        }
        if full:
            state.update(
                {
                    "discriminator": self.discriminator.state_dict(),
                    "opt_g": self.opt_g.state_dict(),
                    "opt_d": self.opt_d.state_dict(),
                    "sched_g": self.sched_g.state_dict(),
                    "sched_d": self.sched_d.state_dict(),
                    "epoch": self.epoch,
                    "best_mel": self.best_mel,
                    "run_id": self.run_id,
                    "random_state": random.getstate(),
                    "numpy_state": np.random.get_state(),
                    "torch_state": torch.get_rng_state(),
                    "cuda_state": torch.cuda.get_rng_state_all()
                    if self.device.type == "cuda"
                    else None,
                }
            )
        path = self.save_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def process_batch(self, batch):
        audio = batch["audio"].to(self.device)
        mel = self.mel(audio)
        self.opt_g.zero_grad(set_to_none=True)
        self.opt_d.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            fake = self.generator(mel)[..., : audio.shape[-1]]
            real_scores, _ = self.discriminator(audio)
            fake_scores, _ = self.discriminator(fake.detach())
            loss_d = discriminator_loss(real_scores, fake_scores)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(
            self.discriminator.parameters(),
            self.config.trainer.grad_clip,
            error_if_nonfinite=True,
        )
        self.opt_d.step()
        self.opt_d.zero_grad(set_to_none=True)
        self.discriminator.requires_grad_(False)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            with torch.no_grad():
                _, real_features = self.discriminator(audio)
            fake_scores, fake_features = self.discriminator(fake)
            loss_adv = generator_loss(fake_scores)
            loss_fm = feature_matching_loss(real_features, fake_features)
        loss_mel = F.l1_loss(self.mel(fake.float()), mel)
        loss_g = (
            loss_adv
            + self.config.loss.feature_weight * loss_fm
            + self.config.loss.mel_weight * loss_mel
        )
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(
            self.generator.parameters(),
            self.config.trainer.grad_clip,
            error_if_nonfinite=True,
        )
        self.opt_g.step()
        self.discriminator.requires_grad_(True)
        return {
            "train/generator": loss_g.item(),
            "train/discriminator": loss_d.item(),
            "train/mel": loss_mel.item(),
            "train/feature": loss_fm.item(),
            "train/adversarial": loss_adv.item(),
            "train/lr": self.opt_g.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def validate(self):
        self.generator.eval()
        total, count = 0.0, 0
        for i, batch in enumerate(self.loaders["val"]):
            if i >= self.config.trainer.val_batches:
                break
            audio = batch["audio"].to(self.device)
            mel = self.mel(audio)
            fake = self.generator(mel)[..., : audio.shape[-1]]
            total += F.l1_loss(self.mel(fake), mel).item() * audio.shape[0]
            count += audio.shape[0]
        if not count:
            raise ValueError("Validation loader is empty")
        item = self.loaders["sample"].dataset[0]
        audio = item["audio"].unsqueeze(0).to(self.device)
        fake = self.generator(self.mel(audio))[..., : audio.shape[-1]]
        sample_dir = self.save_dir / "samples" / str(self.step)
        save_audio(sample_dir / "original.wav", audio[0])
        save_audio(sample_dir / "generated.wav", fake[0])
        self.writer.log_audio("val/original", audio[0], self.step)
        self.writer.log_audio("val/generated", fake[0], self.step)
        from src.utils.plots import compare_plot

        plot = sample_dir / "comparison.png"
        compare_plot(audio[0].cpu(), fake[0].cpu(), plot)
        self.writer.log_image("val/comparison", plot, self.step)
        value = total / count
        self.writer.log({"val/mel": value}, self.step)
        if value < self.best_mel:
            self.best_mel = value
            self.save("best.pt", full=False)
        with (self.save_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": self.step, "val/mel": value}) + "\n")
        self.generator.train()
        return value

    def train(self):
        if self.step >= self.config.trainer.max_steps:
            raise ValueError("Checkpoint already reached trainer.max_steps")
        self.generator.train()
        self.discriminator.train()
        progress = tqdm(total=self.config.trainer.max_steps, initial=self.step)
        last_validation = -1
        try:
            while self.step < self.config.trainer.max_steps:
                for batch in self.loaders["train"]:
                    metrics = self.process_batch(batch)
                    self.step += 1
                    progress.update()
                    if self.step == 1 or self.step % self.config.trainer.log_every == 0:
                        self.writer.log(metrics, self.step)
                        with (self.save_dir / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps({"step": self.step, **metrics}) + "\n")
                        progress.set_postfix(mel=f"{metrics['train/mel']:.3f}")
                    if self.step % self.config.trainer.val_every == 0:
                        self.validate()
                        last_validation = self.step
                    if self.step % self.config.trainer.save_every == 0:
                        self.save()
                    if self.step >= self.config.trainer.max_steps:
                        break
                self.epoch += 1
                self.sched_g.step()
                self.sched_d.step()
            if last_validation != self.step:
                self.validate()
            self.save()
        except KeyboardInterrupt:
            self.save()
            raise
        finally:
            progress.close()
            self.writer.finish()
