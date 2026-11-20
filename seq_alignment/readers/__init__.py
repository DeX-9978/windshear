"""FASTA input/output adapters."""

from .fasta import (
    FastaRecord,
    format_fasta,
    iter_fasta,
    parse_fasta_text,
    read_fasta,
    write_fasta,
)

__all__ = [
    "FastaRecord",
    "format_fasta",
    "iter_fasta",
    "parse_fasta_text",
    "read_fasta",
    "write_fasta",
]
