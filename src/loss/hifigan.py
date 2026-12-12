import torch.nn.functional as F


def discriminator_loss(real, fake):
    return sum(
        ((r.float() - 1) ** 2).mean() + (f.float() ** 2).mean()
        for r, f in zip(real, fake)
    )


def generator_loss(fake):
    return sum(((score.float() - 1) ** 2).mean() for score in fake)


def feature_matching_loss(real, fake):
    return sum(
        F.l1_loss(f.float(), r.detach().float())
        for real_layers, fake_layers in zip(real, fake)
        for r, f in zip(real_layers, fake_layers)
    )
