"""Allow ``python -m seq_alignment``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
