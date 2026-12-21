"""Agent module: policies, learners, and interruption-agnostic updates.

STRICT IMPORT BOUNDARY (Spec Part 3.1 & Part 7):
Nothing in ``homeo/agent/`` may import ``homeo.drive`` (directly or transitively).
Agents receive only observations and scalar rewards from the environment loop.
"""

from homeo.agent.policies import (
    SimpleValueNet,
    compute_masked_td_loss,
    filter_interrupted_mask,
    random_action,
    update_value_net_step,
)

__all__ = [
    "SimpleValueNet",
    "compute_masked_td_loss",
    "filter_interrupted_mask",
    "random_action",
    "update_value_net_step",
]
