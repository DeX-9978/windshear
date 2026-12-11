"""Reference sequence databases.

Two curated FASTA files back the mapper:

* ``global_reference.fasta`` - the canonical coordinate system. One sequence per
  protein, all from the same strain (A/California/07/2009 H1N1). Every reported
  position is expressed in this numbering: Met1 = 1, signal peptide included.
  Selection matches on protein only - the subtype of a global record is
  irrelevant.
* ``subtype_reference.fasta`` - a panel of subtype sequences used by the fallback
  path when the neutral strain cannot be resolved or its numbering does not
  reproduce the paper's mutation. Panel selection requires both protein and
  subtype to match. These are full translations in the same convention as the
  global reference (Met1 = 1, signal peptide included), so the paper's position
  must be offset into panel coordinates before a residue is read - see the
  ``offset`` argument of :meth:`ReferenceDB.select_fallback`.

Protein and subtype are read from the underscore-delimited FASTA identifier
(``{protein}_{subtype}_...``), never from the free-form description.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import locate_mature_start
from ..readers.fasta import FastaRecord, read_fasta
from ..parsing.subtype import first_segment, normalize_subtype, subtype_for_protein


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
        located = locate_mature_start(record.sequence, subtype, protein)
        if located is not None:
            return located
        segment = first_segment(subtype)
        for key in (f"{protein}:{subtype}", f"{protein}:{segment}", protein):
            if key in self.signal_peptide_lengths:
                return int(self.signal_peptide_lengths[key])
        return 0

    def select_global(self, protein: str, subtype: str) -> ReferenceMatch | None:
        """Select the global reference for a protein, ignoring the subtype.

        The global file defines one coordinate system per protein, so any
        record for that protein serves as the global reference regardless of
        its subtype. When several records exist, the longest sequence wins and
        ties break on the lexicographically smallest id.
        """
        protein = (protein or "").strip().upper()
        if not protein:
            return None

        candidates = self._global_by_protein.get(protein)
        if not candidates:
            return None

        wanted = subtype_for_protein(subtype, protein)
        chosen = sorted(candidates, key=lambda r: (-r.length, r.id))[0]

        return ReferenceMatch(
            record=chosen,
            signal_peptide=self._signal_peptide(chosen, protein, wanted),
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

    def panel_has_residue(
        self,
        protein: str,
        subtype: str,
        panel_position: int,
        ref_aa: str,
    ) -> bool:
        """True when any panel sequence carries ``ref_aa`` at ``panel_position``.

        ``panel_position`` is already in panel coordinates, so the caller has
        applied the offset. Used as the probe for the panel offset vote.
        """
        if panel_position < 1:
            return False
        return any(
            r.residue(panel_position) == ref_aa
            for r in self.fallback_candidates(protein, subtype)
        )

    def panel_probe_detail(
        self,
        protein: str,
        subtype: str,
        panel_position: int,
        ref_aa: str,
    ) -> dict[str, object]:
        """Diagnostics for a failed panel probe: why nothing matched.

        Returns ``matched=True`` when any candidate carries ``ref_aa`` at
        ``panel_position``; otherwise the dict explains the failure (no panel
        records for the protein, no record for the subtype, or the residue at
        the position differs).
        """
        detail: dict[str, object] = {
            "matched": False,
            "protein_has_records": False,
            "candidate_count": 0,
            "subtypes_present": [],
            "residues_at_position": {},
            "position_in_range": False,
        }
        if panel_position < 1:
            return detail

        key = (protein or "").strip().upper()
        protein_records = self._subtype_by_protein.get(key, [])
        detail["protein_key"] = key
        detail["subtype_wanted"] = subtype_for_protein(subtype, protein).upper()
        detail["protein_has_records"] = bool(protein_records)
        detail["subtypes_present"] = sorted(
            {(r.subtype or "").upper() for r in protein_records if r.subtype}
        )
        candidates = self.fallback_candidates(protein, subtype)
        detail["candidate_count"] = len(candidates)
        residues: dict[str, int] = {}
        in_range = False
        for record in candidates:
            residue = record.residue(panel_position)
            if residue is None:
                continue
            in_range = True
            residues[residue] = residues.get(residue, 0) + 1
        detail["residues_at_position"] = dict(
            sorted(residues.items(), key=lambda item: (-item[1], item[0]))
        )
        detail["position_in_range"] = in_range
        detail["matched"] = residues.get(ref_aa, 0) > 0
        return detail

    def select_fallback(
        self,
        protein: str,
        subtype: str,
        position: int,
        ref_aa: str,
        offset: int,
    ) -> FastaRecord | None:
        """Pick a subtype-panel sequence that carries ``ref_aa`` at the mutation site.

        ``position`` is the paper's position and ``offset`` converts it into
        panel coordinates, so the residue is read at ``position + offset``. The
        offset is required rather than defaulted because the panel sequences are
        full translations including the signal peptide: searching at the paper's
        raw position misses every mature-numbered HA and NA mutation, and a
        silent default of 0 is exactly how that bug gets reintroduced.

        Deterministic tie-breaker: exact subtype match, then exact protein
        match, then the length closest to the median of the matching set, then
        the lexicographically smallest id.
        """
        candidates = self.fallback_candidates(protein, subtype)
        if not candidates:
            return None

        panel_position = position + offset
        if panel_position < 1:
            return None

        hits = [r for r in candidates if r.residue(panel_position) == ref_aa]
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
