"""Sequence alignment mapper.

Maps influenza mutation positions as numbered in a source paper onto a global
reference coordinate system (Met1 = 1, signal peptide included).

The package imports nothing from ``app.*``; it is driven by
``app.pipeline.alignment_stage`` and communicates through plain data structures
and files.
"""

__version__ = "1.0.0"
