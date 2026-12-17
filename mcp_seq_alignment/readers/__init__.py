"""FASTA input adapters."""

from .fasta import FastaRecord, parse_fasta_text, read_fasta_text

__all__ = [
    "FastaRecord",
    "parse_fasta_text",
    "read_fasta_text",
]
