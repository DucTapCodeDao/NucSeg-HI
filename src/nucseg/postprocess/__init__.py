"""Post-processing: 3-class probabilities -> instance map. OWNER: M4."""

from .watershed import probs_to_instances

__all__ = ["probs_to_instances"]
