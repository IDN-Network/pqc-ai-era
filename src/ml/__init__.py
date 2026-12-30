"""Machine-learning-assisted analysis of lattice problems.

Modules here probe the central question of the project: can modern
learning machinery gain any advantage against the decision-LWE problem
that underpins post-quantum schemes?
"""

from .lwe_attack import DecisionLWEDataset, LogisticDistinguisher
from .mlp import MLPDistinguisher, run_mlp_experiment

__all__ = [
    "DecisionLWEDataset",
    "LogisticDistinguisher",
    "MLPDistinguisher",
    "run_mlp_experiment",
]
