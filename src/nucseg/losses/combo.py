"""Weighted sum of losses: CE + Dice, CE + Dice + Boundary. OWNER: M5.

STATUS: weighted sum implemented (repo setup); weight ``schedule`` TODO(M5).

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
from nucseg.utils.notimpl import todo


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

    def set_progress(self, progress: float) -> None:
        self.progress = float(progress)

    def current_weight(self, i: int) -> float:
        sched = self.schedules[i]
        if not sched:
            return self.weights[i]
        raise todo("M5", "ComboLoss weight schedule (e.g. linear ramp start->end over training)")

    def forward(self, logits, target, ignore=None, batch=None):
        total = 0.0
        self.last_terms = {}
        for i, (name, loss_fn) in enumerate(zip(self.names, self.losses)):
            value = loss_fn(logits, target, ignore=ignore, batch=batch)
            self.last_terms[name] = float(value.detach())
            total = total + self.current_weight(i) * value
        return total
