"""Standalone sequence alignment mapper.

Maps influenza mutation positions as numbered in a source paper onto a global
reference coordinate system (Met1 = 1, signal peptide included).

This package is intentionally independent of the extraction pipeline: it imports
nothing from ``app.*`` and communicates only through files and plain data
structures.
"""

__version__ = "1.0.0"
