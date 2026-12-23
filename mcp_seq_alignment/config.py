"""Configuration for the sequence alignment mapper.

Values come from, in increasing priority: built-in defaults, a ``.env`` file,
and environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent

# Signal peptide sequences per HA subtype. The reference FASTA files carry no
# signal-peptide annotation, so these are the only source. Only HA carries a
# cleaved signal peptide among the influenza proteins.
SIGNAL_PEPTIDES: dict[str, str] = {
    "H1": "MKANLLVLLCALAAADA",
    "H2": "MAIIYLILLFTAVRG",
    "H3": "MKTIIALSYIFCLALG",
    "H4": "MLSIVILFLLIAENSS",
    "H5": "MERIVLLLAIVSLVKS",
    "H6": "MIAIIVVAILATAGRS",
    "H7": "MNTQILVFALVAVIPTNA",
    "H8": "MEKFIAIATLASTNAY",
    "H9": "METKAIIAALLMVTAANA",
    "H10": "MYKVVVIIALLGAVKG",
    "H11": "MEKTLLFAAIFLCVKA",
    "H12": "MEKFIILSTVLAASFAY",
    "H13": "MALNVIATLTLISVCVHA",
    "H14": "MIALOLVALALSHTAYS",
    "H15": "MNTQIIVILVLGLSMVKS",
    "H16": "MMIKVLYFLIIVLGRYSKA",
}

# First residues of the mature HA ectodomain per subtype. Locating this motif in
# a reference sequence yields the signal peptide length for that exact strain,
# which self-corrects for strain variation in the signal peptide itself.
MATURE_STARTS: dict[str, str] = {
    "H1": "DTICIG",
    "H2": "DQICIG",
    "H3": "QDLPGN",
    "H4": "QNYTGN",
    "H5": "DQICIG",
    "H6": "DKICIG",
    "H7": "DKICLG",
    "H8": "DRICIG",
    "H9": "DKICIG",
    "H10": "LDRICL",
    "H11": "DEICIG",
    "H12": "DKICIG",
    "H13": "DRICVG",
    "H14": "QITNGT",
    "H15": "DKICLG",
    "H16": "DKICIG",
}

# Signal peptide lengths, keyed ``PROTEIN:SUBTYPE`` then ``PROTEIN``. Derived
# from ``SIGNAL_PEPTIDES``; used when a reference sequence cannot be scanned.
DEFAULT_SIGNAL_PEPTIDE_LENGTHS: dict[str, int] = {
    **{f"HA:{subtype}": len(seq) for subtype, seq in SIGNAL_PEPTIDES.items()},
    "HA:B": 15,
    "HA": 16,
}


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader; does not overwrite already-set variables."""
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


# How far into a sequence the mature-start motif is searched, and how similar a
# window must be to count as a hit. Signal peptides are 15-19 residues, so a
# 40-residue window is generous while still rejecting unrelated matches.
_MATURE_SEARCH_WINDOW = 40
_MATURE_MIN_SIMILARITY = 0.7


def _ha_subtype_token(subtype: str) -> str:
    """Extract the HA subtype token (``H1``, ``H3``, ``B``) from a subtype."""
    text = (subtype or "").strip().upper()
    if not text:
        return ""
    if text.startswith("H"):
        digits = ""
        for char in text[1:]:
            if not char.isdigit():
                break
            digits += char
        return f"H{digits}" if digits else ""
    return text


# The motif table above describes HA; other proteins have no motif and fall
# through to the length table, then to 0 (no signal peptide).
_MATURE_START_PROTEIN = "HA"


def locate_mature_start(sequence: str, subtype: str, protein: str | None = None) -> int | None:
    """Return the signal peptide length implied by ``sequence``, or ``None``.

    The mature HA ectodomain begins with a subtype-specific motif. Finding that
    motif tells us exactly how many residues the signal peptide occupies in this
    particular strain, which is more reliable than a hardcoded per-subtype
    length. Similarity rather than exact equality is used because field strains
    differ from the motif by a residue or two.
    """
    if protein is not None and protein.strip().upper() != _MATURE_START_PROTEIN:
        return None
    motif = MATURE_STARTS.get(_ha_subtype_token(subtype))
    if not motif or not sequence:
        return None

    width = len(motif)
    limit = min(_MATURE_SEARCH_WINDOW, len(sequence) - width)
    best_index: int | None = None
    best_score = 0.0
    for index in range(0, limit + 1):
        window = sequence[index : index + width]
        score = sum(1 for a, b in zip(window, motif) if a == b) / width
        if score > best_score:
            best_index, best_score = index, score
    if best_index is None or best_score < _MATURE_MIN_SIMILARITY:
        return None
    return best_index


@dataclass
class MapperConfig:
    """All tunables for a mapper run."""

    # --- paths -----------------------------------------------------------
    cache_dir: Path = field(default_factory=lambda: BASE_DIR / "cache" / "ncbi")
    output_dir: Path = field(default_factory=lambda: BASE_DIR / "output_alignments")
    log_dir: Path = field(default_factory=lambda: BASE_DIR / "logs" / "sequence_alignment")

    # --- aligner ---------------------------------------------------------
    mafft_command: str = "wsl mafft"
    mafft_extra_args: list[str] = field(default_factory=list)
    mafft_timeout_s: int = 120

    # --- thresholds ------------------------------------------------------
    # The global reference is fixed and curated (H1N1 A/California/07/2009), so
    # cross-subtype alignments are expected and their lower identity is not a
    # defect. min_identity is only used as a hard gate when require_identity is
    # True; by default nothing is rejected or flagged for low identity.
    min_identity: float = 0.0
    min_coverage: float = 0.50
    require_identity: bool = False

    # --- NCBI ------------------------------------------------------------
    ncbi_email: str | None = None
    ncbi_api_key: str | None = None
    ncbi_tool: str = "windshear-seq-alignment"
    ncbi_max_rps: float = 3.0
    ncbi_timeout_s: int = 30
    ncbi_retries: int = 3
    ncbi_use_cache: bool = True
    ncbi_offline: bool = False

    # --- signal peptides -------------------------------------------------
    signal_peptide_lengths: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_SIGNAL_PEPTIDE_LENGTHS))

    # --- behaviour -------------------------------------------------------
    log_level: str = "INFO"

    # --- HTTP server -----------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8101

    # --- OAuth / authentication ------------------------------------------
    oauth_enabled: bool = False
    oauth_issuer: str = ""
    oauth_audience: str = ""
    oauth_jwks_uri: str = ""
    oauth_resource_server_url: str = ""

    # --- FASTA input limits ---------------------------------------------
    fasta_max_bytes: int = 512_000
    fasta_max_sequences: int = 500

    # --- alignment payload limits ----------------------------------------
    max_records_per_call: int = 10_000

    # --- concurrency limits ----------------------------------------------
    max_concurrent_alignment_global: int = 4
    max_concurrent_alignment_per_user: int = 2

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, env_file: str | Path | None = None) -> "MapperConfig":
        """Build a config from defaults, .env, and environment variables."""
        _load_dotenv(Path(env_file) if env_file else BASE_DIR / ".env")

        return cls(
            cache_dir=Path(_env_str("MAPPER_CACHE_DIR", str(BASE_DIR / "cache" / "ncbi")) or ""),
            output_dir=Path(_env_str("MAPPER_OUTPUT_DIR", str(BASE_DIR / "output_alignments")) or ""),
            log_dir=Path(_env_str("MAPPER_LOG_DIR", str(BASE_DIR / "logs" / "sequence_alignment")) or ""),
            mafft_command=_env_str("MAFFT_COMMAND", "wsl mafft") or "wsl mafft",
            mafft_timeout_s=_env_int("MAPPER_MAFFT_TIMEOUT", 120),
            min_identity=_env_float("MAPPER_MIN_IDENTITY", 0.0),
            min_coverage=_env_float("MAPPER_MIN_COVERAGE", 0.85),
            require_identity=_env_bool("MAPPER_REQUIRE_IDENTITY", False),
            ncbi_email=_env_str("NCBI_EMAIL") or _env_str("UNPAYWALL_EMAIL"),
            ncbi_api_key=_env_str("NCBI_API_KEY"),
            ncbi_tool=_env_str("NCBI_TOOL", "windshear-seq-alignment") or "windshear-seq-alignment",
            ncbi_max_rps=_env_float("NCBI_MAX_RPS", 3.0),
            ncbi_timeout_s=_env_int("HTTP_TIMEOUT", 30),
            ncbi_retries=_env_int("MAPPER_NCBI_RETRIES", 3),
            ncbi_use_cache=_env_bool("MAPPER_NCBI_CACHE", True),
            ncbi_offline=_env_bool("MAPPER_NCBI_OFFLINE", False),
            log_level=_env_str("MAPPER_LOG_LEVEL", "INFO") or "INFO",
            host=_env_str("ALIGNMENT_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("ALIGNMENT_PORT", 8101),
            oauth_enabled=_env_bool("OAUTH_ENABLED", False),
            oauth_issuer=_env_str("OAUTH_ISSUER") or "",
            oauth_audience=_env_str("OAUTH_AUDIENCE") or "",
            oauth_jwks_uri=_env_str("OAUTH_JWKS_URI") or "",
            oauth_resource_server_url=_env_str("OAUTH_RESOURCE_SERVER_URL") or "",
            fasta_max_bytes=_env_int("FASTA_MAX_BYTES", 512_000),
            fasta_max_sequences=_env_int("FASTA_MAX_SEQUENCES", 500),
            max_records_per_call=_env_int("ALIGNMENT_MAX_RECORDS", 10_000),
            max_concurrent_alignment_global=_env_int("MAX_CONCURRENT_ALIGNMENT_GLOBAL", 4),
            max_concurrent_alignment_per_user=_env_int("MAX_CONCURRENT_ALIGNMENT_PER_USER", 2),
        )

    # ------------------------------------------------------------------
    def ensure_dirs(self) -> None:
        for path in (self.cache_dir, self.output_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)

    def echo(self) -> dict[str, Any]:
        """Config snapshot for the run summary, with secrets redacted."""
        data = asdict(self)
        for key in ("cache_dir", "output_dir", "log_dir"):
            data[key] = str(data[key])
        if data.get("ncbi_api_key"):
            data["ncbi_api_key"] = "***"
        return data
