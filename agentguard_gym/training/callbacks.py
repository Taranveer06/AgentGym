from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KLSchedule:
    start_kl: float = 0.08
    end_kl: float = 0.01
    warmup_steps: int = 200

    def value_at(self, step: int) -> float:
        if step <= 0:
            return self.start_kl
        if step >= self.warmup_steps:
            return self.end_kl
        t = step / float(self.warmup_steps)
        return self.start_kl + (self.end_kl - self.start_kl) * t
