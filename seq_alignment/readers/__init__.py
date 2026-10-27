"""Input/output adapters: FASTA and extraction datasets."""

from .csv_dataset import read_csv
from .json_dataset import read_results_json
from .sqlite_dataset import (
    DatasetError,
    dataset_columns,
    list_datasets,
    read_dataset,
    table_name,
)
from .fasta import (
    FastaRecord,
    format_fasta,
    iter_fasta,
    parse_fasta_text,
    read_fasta,
    write_fasta,
)

__all__ = [
    "DatasetError",
    "FastaRecord",
    "dataset_columns",
    "format_fasta",
    "iter_fasta",
    "list_datasets",
    "parse_fasta_text",
    "read_csv",
    "read_dataset",
    "read_fasta",
    "read_results_json",
    "table_name",
    "write_fasta",
]
