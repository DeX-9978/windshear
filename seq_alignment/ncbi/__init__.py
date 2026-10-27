"""NCBI access: client, cache, GenBank parsing and candidate ranking."""

from .cache import NcbiCache
from .candidates import Candidate, best_candidate, explain_rejections, rank_candidates
from .client import NcbiClient, NcbiError, RateLimiter
from .genbank import CdsFeature, GenBankRecord, parse_genbank, parse_genbank_file
from .resolver import BackgroundResolver, BackgroundResult

__all__ = [
    "BackgroundResolver",
    "BackgroundResult",
    "Candidate",
    "CdsFeature",
    "GenBankRecord",
    "NcbiCache",
    "NcbiClient",
    "NcbiError",
    "RateLimiter",
    "best_candidate",
    "parse_genbank",
    "parse_genbank_file",
    "rank_candidates",
    "explain_rejections",
]
