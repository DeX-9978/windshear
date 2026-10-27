"""Configuration for the sequence alignment mapper.

Values come from, in increasing priority: built-in defaults, a ``.env`` file,
environment variables, and an explicit JSON config file passed on the CLI.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
BASE_DIR = MODULE_DIR.parent

# Canonical influenza protein -> segment number. Used to rank NCBI CDS
# candidates and to sanity-check the requested protein.
PROTEIN_SEGMENTS: dict[str, int] = {
    "PB2": 1,
    "PB1": 2,
    "PB1-F2": 2,
    "PA": 3,
    "PA-X": 3,
    "HA": 4,
    "NP": 5,
    "NA": 6,
    "M1": 7,
    "M2": 7,
    "BM2": 7,
    "NS1": 8,
    "NS2": 8,
    "NEP": 8,
    "NB": 8,
}

# Protein name fragments as they appear in GenBank /product qualifiers.
PROTEIN_PRODUCT_ALIASES: dict[str, tuple[str, ...]] = {
    "PB2": ("polymerase pb2", "pb2", "polymerase basic protein 2"),
    "PB1": ("polymerase pb1", "pb1", "polymerase basic protein 1"),
    "PB1-F2": ("pb1-f2", "pb1-f2 protein", "pb1f2"),
    "PA": ("polymerase pa", "pa protein", "polymerase acidic protein"),
    "PA-X": ("pa-x", "pa-x protein", "pax"),
    "HA": ("hemagglutinin", "haemagglutinin", "ha"),
    "NP": ("nucleoprotein", "nucleocapsid protein", "np"),
    "NA": ("neuraminidase", "na"),
    "M1": ("matrix protein 1", "m1", "matrix protein"),
    "M2": ("matrix protein 2", "m2", "ion channel protein"),
    "BM2": ("bm2", "bm2 protein"),
    "NS1": ("non-structural protein 1", "ns1", "ns1 protein"),
    "NS2": ("non-structural protein 2", "ns2", "nuclear export protein", "nep"),
    "NEP": ("nuclear export protein", "nep", "non-structural protein 2", "ns2"),
    "NB": ("nb", "nb protein"),
}

# Proteins whose mature form has no cleaved signal peptide. Only HA carries a
# cleaved signal peptide among the influenza proteins; NA has none despite
# being a surface glycoprotein.
NO_SIGNAL_PEPTIDE: frozenset[str] = frozenset(
    {
        "NA",
        "M1",
        "M2",
        "BM2",
        "NP",
        "NS1",
        "NS2",
        "NEP",
        "NB",
        "PB1",
        "PB1-F2",
        "PB2",
        "PA",
        "PA-X",
    }
)

# Signal peptide sequences per HA subtype. The reference FASTA files carry no
# signal-peptide annotation, so these are the only source. Only HA carries a
# cleaved signal peptide among the influenza proteins (see
# ``NO_SIGNAL_PEPTIDE``).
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


def locate_mature_start(sequence: str, subtype: str) -> int | None:
    """Return the signal peptide length implied by ``sequence``, or ``None``.

    The mature HA ectodomain begins with a subtype-specific motif. Finding that
    motif tells us exactly how many residues the signal peptide occupies in this
    particular strain, which is more reliable than a hardcoded per-subtype
    length. Similarity rather than exact equality is used because field strains
    differ from the motif by a residue or two.
    """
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
    db_path: Path = field(default_factory=lambda: BASE_DIR / "extraction.db")
    global_reference_path: Path = field(default_factory=lambda: MODULE_DIR / "references" / "global_reference.fasta")
    subtype_reference_path: Path = field(default_factory=lambda: MODULE_DIR / "references" / "subtype_reference.fasta")
    cache_dir: Path = field(default_factory=lambda: BASE_DIR / "cache" / "ncbi")
    output_dir: Path = field(default_factory=lambda: BASE_DIR / "output")
    log_dir: Path = field(default_factory=lambda: BASE_DIR / "logs")

    # --- aligner ---------------------------------------------------------
    mafft_command: str = "wsl mafft"
    mafft_extra_args: list[str] = field(default_factory=list)
    mafft_timeout_s: int = 120

    # --- thresholds ------------------------------------------------------
    min_identity: float = 0.80
    min_coverage: float = 0.85
    # The global reference defines the coordinate system, so a cross-subtype
    # background (H3N2 NA against an H1N1 NA reference, ~46% identity) is still
    # aligned and mapped. Set to True to reject such alignments outright.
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
    max_records: int | None = None
    fail_fast: bool = False
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, config_path: str | Path | None = None, env_file: str | Path | None = None) -> "MapperConfig":
        """Build a config from defaults, .env, environment, then JSON file."""
        _load_dotenv(Path(env_file) if env_file else BASE_DIR / ".env")

        cfg = cls(
            db_path=Path(_env_str("MAPPER_DB_PATH", str(BASE_DIR / "extraction.db")) or ""),
            global_reference_path=Path(
                _env_str("MAPPER_GLOBAL_REFERENCE", str(MODULE_DIR / "references" / "global_reference.fasta")) or ""
            ),
            subtype_reference_path=Path(
                _env_str("MAPPER_SUBTYPE_REFERENCE", str(MODULE_DIR / "references" / "subtype_reference.fasta")) or ""
            ),
            cache_dir=Path(_env_str("MAPPER_CACHE_DIR", str(BASE_DIR / "cache" / "ncbi")) or ""),
            output_dir=Path(_env_str("MAPPER_OUTPUT_DIR", str(BASE_DIR / "output")) or ""),
            log_dir=Path(_env_str("MAPPER_LOG_DIR", str(BASE_DIR / "logs")) or ""),
            mafft_command=_env_str("MAFFT_COMMAND", "wsl mafft") or "wsl mafft",
            mafft_timeout_s=_env_int("MAPPER_MAFFT_TIMEOUT", 120),
            min_identity=_env_float("MAPPER_MIN_IDENTITY", 0.80),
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
        )

        if config_path:
            cfg._apply_json(Path(config_path))
        return cfg

    def _apply_json(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        path_fields = {
            "db_path",
            "global_reference_path",
            "subtype_reference_path",
            "cache_dir",
            "output_dir",
            "log_dir",
        }
        for key, value in data.items():
            if not hasattr(self, key):
                continue
            if key in path_fields:
                setattr(self, key, Path(value))
            elif key == "signal_peptide_lengths":
                merged = dict(self.signal_peptide_lengths)
                merged.update({str(k): int(v) for k, v in value.items()})
                self.signal_peptide_lengths = merged
            else:
                setattr(self, key, value)

    # ------------------------------------------------------------------
    def signal_peptide_length(self, protein: str, subtype: str, sequence: str | None = None) -> int:
        """Deterministic signal peptide length for a protein/subtype pair.

        When ``sequence`` is given, the mature-start motif is located in it so
        the length reflects that exact strain rather than a subtype average.
        """
        protein = protein.upper()
        if protein in NO_SIGNAL_PEPTIDE:
            return 0
        if sequence:
            located = locate_mature_start(sequence, subtype)
            if located is not None:
                return located
        for key in (f"{protein}:{subtype}", f"{protein}:{subtype[:2]}", protein):
            if key in self.signal_peptide_lengths:
                return int(self.signal_peptide_lengths[key])
        return 0

    def ensure_dirs(self) -> None:
        for path in (self.cache_dir, self.output_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)

    def echo(self) -> dict[str, Any]:
        """Config snapshot for the run summary, with secrets redacted."""
        data = asdict(self)
        for key in ("db_path", "global_reference_path", "subtype_reference_path", "cache_dir", "output_dir", "log_dir"):
            data[key] = str(data[key])
        if data.get("ncbi_api_key"):
            data["ncbi_api_key"] = "***"
        return data

    def validate(self) -> list[str]:
        """Return a list of human-readable problems; empty means valid."""
        problems: list[str] = []
        if not self.db_path.is_file():
            problems.append(f"db_path does not exist: {self.db_path}")
        if not self.global_reference_path.is_file():
            problems.append(f"global_reference_path does not exist: {self.global_reference_path}")
        if not self.subtype_reference_path.is_file():
            problems.append(f"subtype_reference_path does not exist: {self.subtype_reference_path}")
        if not 0.0 <= self.min_identity <= 1.0:
            problems.append("min_identity must be between 0 and 1")
        if not 0.0 <= self.min_coverage <= 1.0:
            problems.append("min_coverage must be between 0 and 1")
        if not self.mafft_command.strip():
            problems.append("mafft_command must not be empty")
        if not self.ncbi_email:
            problems.append("ncbi_email is not set (NCBI asks for a contact address)")
        return problems
