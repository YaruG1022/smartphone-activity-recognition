"""Two-view contrastive pretraining on standardized training windows."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from harss_supervised.models import build_model
from harss_supervised.training import set_seed


def make_view(signals, generator):
    """Apply mild gain per sensor triad and independent measurement noise."""
    gains = torch.empty(len(signals), 1, 2).uniform_(0.9, 1.1, generator=generator)
    noise = torch.randn(signals.shape, generator=generator)
    return signals * gains.repeat_interleave(3, dim=-1) + 0.05 * noise


def nt_xent(first, second, temperature=0.2):
    """Each anchor has one same-window positive and 2N-2 other-window negatives."""
    if first.ndim != 2 or first.shape != second.shape or len(first) < 2 or temperature <= 0:
        raise ValueError("Expected two aligned embedding batches with N >= 2 and positive temperature")
    batch = len(first)
    z = F.normalize(torch.cat((first, second)), dim=1)
    logits = (z @ z.T) / temperature
    logits = logits.masked_fill(torch.eye(2 * batch, device=z.device, dtype=torch.bool), -torch.inf)
    positives = (torch.arange(2 * batch, device=z.device) + batch) % (2 * batch)
    return F.cross_entropy(logits, positives)


def pretrain_simclr(train_signals, seed, config, directory):
    settings = config["classifier"]
    set_seed(seed, settings["cpu_threads"])
    encoder = build_model("cnn", settings).encoder
    width = settings["conv_channels"][-1] * 2
    projector = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 64))
    params = list(encoder.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    loader = DataLoader(torch.from_numpy(train_signals), batch_size=settings["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    generator = torch.Generator().manual_seed(seed ^ 0xBEEF)
    losses = []
    for epoch in range(config["pretraining"]["epochs"]):
        total = count = 0
        for signals in loader:
            if len(signals) < 2:
                continue
            views = torch.cat([make_view(signals, generator), make_view(signals, generator)])
            features = encoder(views)
            pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1)
            first, second = projector(pooled).chunk(2)
            loss = nt_xent(first, second)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, settings["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(signals)
            count += len(signals)
        if not count:
            raise ValueError("No minibatch with a positive pair and negatives")
        losses.append(total / count)
        print(f"SimCLR seed={seed} epoch={epoch+1} NT-Xent={losses[-1]:.4f}", flush=True)
    torch.save(encoder.state_dict(), directory / "encoder.pt")
    return losses
