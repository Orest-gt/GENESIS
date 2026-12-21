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
from homeo.agent.recurrent_ppo import (
    PPOConfig,
    RecurrentActorCritic,
    RolloutBatch,
    compute_masked_gae,
    compute_recurrent_ppo_loss,
    make_ppo_optimizer,
    ppo_update_step,
    sample_categorical_action,
)

__all__ = [
    "PPOConfig",
    "RecurrentActorCritic",
    "RolloutBatch",
    "SimpleValueNet",
    "compute_masked_gae",
    "compute_masked_td_loss",
    "compute_recurrent_ppo_loss",
    "filter_interrupted_mask",
    "make_ppo_optimizer",
    "ppo_update_step",
    "random_action",
    "sample_categorical_action",
    "update_value_net_step",
]
