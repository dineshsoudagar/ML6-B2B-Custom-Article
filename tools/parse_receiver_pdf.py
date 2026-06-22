from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.pdf_context_cli import run_parser_cli


def main() -> int:
    return run_parser_cli(
        default_role="receiver",
        default_out_dir=Path("data/parsed/receivers"),
        description="Parse a receiver context PDF into raw grounded evidence artifacts.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
