"""Typed, outcome-grounded software control.

Heavy learning and server dependencies are loaded only by their optional modules.
"""

from .contracts import Candidate, Decision, Observation, Outcome
from .proposals import InvalidationResult, PendingProposal, ProposalIndex, StateChange

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("reflexmesh")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "Candidate", "Decision", "Observation", "Outcome", "InvalidationResult",
    "PendingProposal", "ProposalIndex", "StateChange", "__version__"
]
