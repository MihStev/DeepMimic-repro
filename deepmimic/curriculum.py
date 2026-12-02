"""Episode length curriculum of the original DeepMimic (cRLSceneSimChar::UpdateTimerParams).

The time limit is blended from start_seconds to end_seconds with lerp = (samples / anneal_samples)^power
(cAnnealer eTypePow, power 4). The original args use min = max for both limits, so the limit is
deterministic: 0.5 s -> 20 s over 32M samples.
"""
from dataclasses import asdict, dataclass, fields


@dataclass
class EpisodeCurriculum:
    start_seconds: float = 0.5
    end_seconds: float = 20.0
    anneal_samples: float = 32e6
    power: float = 4.0

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown curriculum keys: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in d.items()})

    def to_dict(self):
        return asdict(self)

    def progress(self, samples):
        return min(max(samples / self.anneal_samples, 0.0), 1.0) ** self.power

    def seconds(self, samples):
        return self.start_seconds + (self.end_seconds - self.start_seconds) * self.progress(samples)
