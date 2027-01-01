"""Sensor failures applied at test time."""

import torch

# (scenario, severity). In the first group the model is told a sensor is gone. In the
# second it is not: the mask still says everything is fine.
SCENARIOS = (
    ("clean", 0.0),
    ("ppg_missing", 0.0),
    ("acc_missing", 0.0),
    ("ppg_noise", 0.5),
    ("ppg_noise", 1.0),
    ("ppg_noise", 2.0),
    ("contact_loss", 0.25),
    ("contact_loss", 0.5),
)


def label(scenario, severity):
    return scenario if severity == 0 else f"{scenario}_{severity:g}"


def corrupt(ppg, acc, scenario="clean", severity=0.0, generator=None):
    """Return (ppg, acc, mask).

    ppg_noise adds white noise with SD = severity x the window's own SD.
    contact_loss holds the PPG flat for a random stretch covering `severity` of the window.
    """
    n, _, steps = ppg.shape
    mask = ppg.new_ones(n, 2)
    if scenario == "ppg_missing":
        mask[:, 0] = 0
        ppg = torch.zeros_like(ppg)
    elif scenario == "acc_missing":
        mask[:, 1] = 0
        acc = torch.zeros_like(acc)
    elif scenario == "ppg_noise":
        noise = torch.randn(ppg.shape, device=ppg.device, generator=generator)
        ppg = ppg + severity * ppg.std(-1, keepdim=True) * noise
    elif scenario == "contact_loss":
        length = int(severity * steps)
        start = torch.randint(
            0, steps - length + 1, (n, 1, 1), device=ppg.device, generator=generator
        )
        t = torch.arange(steps, device=ppg.device)
        lost = (t >= start) & (t < start + length)
        ppg = torch.where(lost, ppg.gather(-1, start), ppg)
    elif scenario != "clean":
        raise ValueError(f"Unknown scenario {scenario!r}")
    return ppg, acc, mask
