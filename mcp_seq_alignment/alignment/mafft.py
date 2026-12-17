"""MAFFT aligner implementation.

The command is configured as a string (for example ``wsl mafft``) and split
with :func:`shlex.split` so no shell is involved. Sequences are passed on
stdin and the aligned FASTA is read from stdout.

Note on WSL: ``wsl`` writes a systemd warning to stderr even when the command
succeeds, so success is judged by exit code plus parseable stdout, never by an
empty stderr.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass

from ..readers.fasta import parse_fasta_text
from ..log_config import get_logger
from .base import AlignerError, AlignmentResult

log = get_logger("alignment.mafft")

_VERSION_RE = re.compile(r"\bv?\d+\.\d+")


@dataclass
class MafftAligner:
    """Run MAFFT through a configured command."""

    command: str = "wsl mafft"
    extra_args: tuple[str, ...] = ()
    timeout_s: int = 120
    _version: str | None = None

    def _argv(self, *args: str) -> list[str]:
        argv = shlex.split(self.command, posix=True)
        if not argv:
            raise AlignerError("mafft_command is empty")
        return [*argv, *self.extra_args, *args]

    # ------------------------------------------------------------------
    def version(self) -> str | None:
        """Probe and cache the MAFFT version string."""
        if self._version is not None:
            return self._version
        try:
            completed = subprocess.run(
                self._argv("--version"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("mafft version probe failed", extra={"extra_fields": {"error": str(exc)}})
            return None

        output = f"{completed.stdout}\n{completed.stderr}"
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        # MAFFT prints e.g. "v7.526 (2024/Apr/26)" on stderr, with no "mafft" token.
        for line in lines:
            if "mafft" in line.lower() and any(ch.isdigit() for ch in line):
                self._version = line
                return self._version
        for line in lines:
            if _VERSION_RE.search(line):
                self._version = line
                return self._version
        return None

    # ------------------------------------------------------------------
    def align(self, ref_id: str, ref_sequence: str, query_id: str, query_sequence: str) -> AlignmentResult:
        """Align two sequences and return the gapped pair."""
        if not ref_sequence or not query_sequence:
            raise AlignerError("cannot align empty sequence")

        fasta_in = f">{ref_id}\n{ref_sequence}\n>{query_id}\n{query_sequence}\n"
        argv = self._argv("--quiet", "-")

        try:
            completed = subprocess.run(
                argv,
                input=fasta_in,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AlignerError(f"MAFFT timed out after {self.timeout_s}s") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise AlignerError(f"MAFFT could not be started: {exc}") from exc

        if completed.returncode != 0:
            raise AlignerError(
                f"MAFFT exited with {completed.returncode}: {(completed.stderr or '').strip()[:400]}"
            )

        records = parse_fasta_text(completed.stdout or "")
        if len(records) != 2:
            raise AlignerError(
                f"MAFFT returned {len(records)} sequences, expected 2: {(completed.stderr or '').strip()[:400]}"
            )

        by_id = {record.id: record.sequence for record in records}
        ref_aligned = by_id.get(ref_id)
        query_aligned = by_id.get(query_id)
        if ref_aligned is None or query_aligned is None:
            # Fall back to input order when MAFFT rewrote the identifiers.
            ref_aligned, query_aligned = records[0].sequence, records[1].sequence

        if len(ref_aligned) != len(query_aligned):
            raise AlignerError("MAFFT returned sequences of unequal aligned length")

        warnings: list[str] = []
        stderr_text = (completed.stderr or "").strip()
        if stderr_text and "systemd" not in stderr_text.lower():
            warnings.append(f"mafft stderr: {stderr_text[:200]}")

        return AlignmentResult(
            ref_id=ref_id,
            query_id=query_id,
            ref_aligned=ref_aligned,
            query_aligned=query_aligned,
            ref_sequence=ref_sequence,
            query_sequence=query_sequence,
            warnings=warnings,
        )
