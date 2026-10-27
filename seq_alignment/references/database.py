"""Reference sequence databases.

Two curated FASTA files back the mapper:

* ``global_reference.fasta`` - the canonical coordinate system. One sequence per
  protein, all from the same strain (A/California/07/2009 H1N1). Every reported
  position is expressed in this numbering: Met1 = 1, signal peptide included.
* ``subtype_reference.fasta`` - a panel of subtype sequences used by the fallback
  path when the neutral strain cannot be resolved.

Protein and subtype are read from the underscore-delimited FASTA identifier
(``{protein}_{subtype}_...``), never from the free-form description.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import NO_SIGNAL_PEPTIDE, locate_mature_start
from ..readers.fasta import FastaRecord, read_fasta
from ..parsing.subtype import normalize_subtype, subtype_for_protein


@dataclass
class ReferenceMatch:
    """A reference selected for a protein/subtype pair."""

    record: FastaRecord
    signal_peptide: int
    warnings: list[str] = field(default_factory=list)


class ReferenceDB:
    """Loaded reference FASTA files with protein/subtype selection."""

    def __init__(
        self,
        global_records: list[FastaRecord],
        subtype_records: list[FastaRecord],
        signal_peptide_lengths: dict[str, int] | None = None,
    ) -> None:
        self.global_records = global_records
        self.subtype_records = subtype_records
        self.signal_peptide_lengths = signal_peptide_lengths or {}
        self._global_by_protein: dict[str, list[FastaRecord]] = {}
        self._subtype_by_protein: dict[str, list[FastaRecord]] = {}
        for record in global_records:
            key = (record.protein or "").upper()
            if key:
                self._global_by_protein.setdefault(key, []).append(record)
        for record in subtype_records:
            key = (record.protein or "").upper()
            if key:
                self._subtype_by_protein.setdefault(key, []).append(record)

    @classmethod
    def load(
        cls,
        global_path: str | Path,
        subtype_path: str | Path,
        signal_peptide_lengths: dict[str, int] | None = None,
    ) -> "ReferenceDB":
        global_records = read_fasta(global_path) if Path(global_path).is_file() else []
        subtype_records = read_fasta(subtype_path) if Path(subtype_path).is_file() else []
        return cls(global_records, subtype_records, signal_peptide_lengths)

    # ------------------------------------------------------------------
    def expected_lengths(self) -> dict[str, int]:
        """Median global-reference length per protein.

        Used to reject NCBI candidates whose translation is wildly the wrong
        size (a 697 aa "NP" is not an influenza nucleoprotein).
        """
        lengths: dict[str, list[int]] = {}
        for record in self.global_records:
            protein = (record.protein or "").strip().upper()
            if protein and record.sequence:
                lengths.setdefault(protein, []).append(len(record.sequence))
        result: dict[str, int] = {}
        for protein, values in lengths.items():
            values.sort()
            result[protein] = values[len(values) // 2]
        return result

    def proteins(self) -> list[str]:
        """Proteins present in the global reference, sorted."""
        return sorted(self._global_by_protein)

    # ------------------------------------------------------------------
    def _signal_peptide(self, record: FastaRecord, protein: str, subtype: str) -> int:
        if record.signal_peptide is not None:
            return int(record.signal_peptide)
        if protein.upper() not in NO_SIGNAL_PEPTIDE:
            located = locate_mature_start(record.sequence, subtype)
            if located is not None:
                return located
        for key in (f"{protein}:{subtype}", f"{protein}:{subtype[:2]}", protein):
            if key in self.signal_peptide_lengths:
                return int(self.signal_peptide_lengths[key])
        return 0

    def select_global(self, protein: str, subtype: str) -> ReferenceMatch | None:
        """Select the global reference for a protein.

        The global file defines one coordinate system per protein, so the
        subtype only breaks ties when several records exist for the same
        protein. A subtype mismatch is reported as a warning, never a failure:
        an H3 HA mutation is still expressed in the H1 global coordinates.
        """
        protein = (protein or "").strip().upper()
        if not protein:
            return None

        candidates = self._global_by_protein.get(protein)
        if not candidates:
            return None

        wanted = subtype_for_protein(subtype, protein)
        canonical = normalize_subtype(subtype)

        exact: list[FastaRecord] = []
        for record in candidates:
            rec_subtype = (record.subtype or "").upper()
            if not wanted:
                continue
            if rec_subtype == wanted.upper():
                exact.append(record)
            elif canonical and normalize_subtype(rec_subtype) == canonical:
                exact.append(record)

        warnings: list[str] = []
        if exact:
            chosen = sorted(exact, key=lambda r: (-r.length, r.id))[0]
        else:
            chosen = sorted(candidates, key=lambda r: (-r.length, r.id))[0]
            if wanted:
                warnings.append(
                    f"global reference for {protein} is {chosen.subtype or 'unknown subtype'} "
                    f"({chosen.id}); paper subtype {canonical or wanted} mapped onto it"
                )

        return ReferenceMatch(
            record=chosen,
            signal_peptide=self._signal_peptide(chosen, protein, wanted or canonical),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    def fallback_candidates(self, protein: str, subtype: str) -> list[FastaRecord]:
        """Subtype-panel records matching a protein and subtype."""
        protein = (protein or "").strip().upper()
        records = self._subtype_by_protein.get(protein, [])
        if not records:
            return []

        wanted = subtype_for_protein(subtype, protein)
        canonical = normalize_subtype(subtype)

        matches: list[FastaRecord] = []
        for record in records:
            rec_subtype = (record.subtype or "").upper()
            if not wanted:
                matches.append(record)
            elif rec_subtype == wanted.upper():
                matches.append(record)
            elif canonical and normalize_subtype(rec_subtype) == canonical:
                matches.append(record)
        return matches

    def select_fallback(
        self,
        protein: str,
        subtype: str,
        position: int,
        ref_aa: str,
    ) -> FastaRecord | None:
        """Pick a subtype-panel sequence whose residue at ``position`` is ``ref_aa``.

        Deterministic tie-breaker: exact subtype match, then exact protein
        match, then the length closest to the median of the matching set, then
        the lexicographically smallest id.
        """
        candidates = self.fallback_candidates(protein, subtype)
        if not candidates:
            return None

        hits = [r for r in candidates if r.residue(position) == ref_aa]
        if not hits:
            return None

        lengths = sorted(r.length for r in hits)
        median = lengths[len(lengths) // 2]
        wanted = subtype_for_protein(subtype, protein).upper()

        def sort_key(record: FastaRecord) -> tuple[int, int, int, str]:
            exact_subtype = 0 if (record.subtype or "").upper() == wanted else 1
            exact_protein = 0 if (record.protein or "").upper() == (protein or "").upper() else 1
            return (exact_subtype, exact_protein, abs(record.length - median), record.id)

        return sorted(hits, key=sort_key)[0]

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, object]:
        """Summary of loaded references, for the run summary."""
        return {
            "global_count": len(self.global_records),
            "subtype_count": len(self.subtype_records),
            "global": [r.to_dict() for r in self.global_records],
        }
