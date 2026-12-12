from pathlib import Path

import wandb


class WandBWriter:
    def __init__(self, config, save_dir, run_id=None):
        self.run = wandb.init(
            project=config["writer"]["project"],
            name=config["writer"]["name"],
            entity=config["writer"].get("entity"),
            mode=config["writer"]["mode"],
            dir=str(save_dir),
            config=config,
            id=run_id,
            resume="allow" if run_id else None,
        )

        self.run.define_metric("step")
        self.run.define_metric("*", step_metric="step")

    def log(self, metrics, step):
        self.run.log({"step": step, **metrics})

    def log_audio(self, name, audio, step, sr=22050):
        self.log(
            {name: wandb.Audio(audio.detach().cpu().squeeze().numpy(), sample_rate=sr)},
            step,
        )

    def log_image(self, name, path, step):
        self.log({name: wandb.Image(str(path))}, step)

    def finish(self):
        self.run.finish()
