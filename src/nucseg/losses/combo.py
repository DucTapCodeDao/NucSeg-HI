"""Weighted sum of losses: CE + Dice, CE + Dice + Boundary. OWNER: M5.

STATUS: DONE (weighted sum: repo setup; weight ``schedule``: M5-04).

Weight schedule (optional, per term), driven by ``self.progress`` in [0, 1]
(fraction of training done, set by the trainer with ``set_progress(step / max_steps)``):

    schedule: {type: linear, start: a, end: b}
        weight = a + (b - a) * progress        (progress clipped to [0, 1])

Without a schedule the term uses its fixed ``weight``. With a schedule the
``weight`` key is ignored (``start`` defaults to it if omitted). Following
Kervadec et al., the boundary term starts small and grows during training.

Config example (configs/loss/ce_dice_boundary.yaml)::

    loss:
      name: combo
      terms:
        - {name: ce,       weight: 1.0}
        - {name: dice,     weight: 1.0}
        - {name: boundary, weight: 0.01, schedule: {type: linear, start: 0.01, end: 1.0}}
"""

from __future__ import annotations

from torch import nn

from nucseg.losses import LOSSES

SCHEDULE_TYPES = ("linear",)


@LOSSES.register("combo")
class ComboLoss(nn.Module):
    def __init__(self, terms: list[dict], **_: object) -> None:
        super().__init__()
        from nucseg.losses import build_loss

        self.names: list[str] = []
        self.weights: list[float] = []
        self.schedules: list[dict | None] = []
        losses = []
        for term in terms:
            term = dict(term)
            self.weights.append(float(term.pop("weight", 1.0)))
            self.schedules.append(term.pop("schedule", None))
            self.names.append(term["name"])
            losses.append(build_loss(term))
        self.losses = nn.ModuleList(losses)
        self.progress = 0.0  # fraction of training done, set by the trainer each step
        self.last_terms: dict[str, float] = {}  # for logging each component
        for i in range(len(self.names)):
            self.current_weight(i)  # fail fast on a bad schedule (at build time, not mid-run)

    def set_progress(self, progress: float) -> None:
        self.progress = float(progress)

    def current_weight(self, i: int) -> float:
        sched = self.schedules[i]
        if not sched:
            return self.weights[i]
        kind = sched.get("type", "linear")
        if kind not in SCHEDULE_TYPES:
            raise ValueError(
                f"Unknown schedule type {kind!r} for loss term {self.names[i]!r}; "
                f"expected one of {SCHEDULE_TYPES}"
            )
        start = float(sched.get("start", self.weights[i]))
        end = float(sched["end"])
        t = min(max(self.progress, 0.0), 1.0)
        return start + (end - start) * t

    def forward(self, logits, target, ignore=None, batch=None):
        total = 0.0
        self.last_terms = {}
        for i, (name, loss_fn) in enumerate(zip(self.names, self.losses)):
            value = loss_fn(logits, target, ignore=ignore, batch=batch)
            self.last_terms[name] = float(value.detach())
            total = total + self.current_weight(i) * value
        return total
