"""Typed, outcome-grounded software control.

Heavy learning and server dependencies are loaded only by their optional modules.
"""

from .contracts import Candidate, Decision, Observation, Outcome
from .proposals import InvalidationResult, PendingProposal, ProposalIndex, StateChange

__version__ = "0.1.4"
__all__ = [
    "Candidate", "Decision", "Observation", "Outcome", "InvalidationResult",
    "PendingProposal", "ProposalIndex", "StateChange", "__version__"
]
