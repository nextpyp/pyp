"""Existing whitespace-split STAR loop handling shared by Warp and its checker."""
from pathlib import Path


def scan_star_loop_rows(lines, block_name=None):
    """Yield ``(line_index, block, columns, tokens)`` for each STAR loop data row.

    ``columns`` are the loop's column names without their leading underscore and
    ``tokens`` is the row split on whitespace. A reader can name one block
    to avoid tokenizing unrelated rows; rewrites use the default all-block scan.
    """
    block = None
    columns = None
    in_loop = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("data_"):
            block = stripped[len("data_") :].split()[0] if stripped != "data_" else ""
            columns = None
            in_loop = False
        elif stripped == "loop_":
            in_loop = True
            columns = []
        elif in_loop and columns is not None and stripped.startswith("_"):
            columns.append(stripped.split()[0][1:])
        elif in_loop and columns and stripped and not stripped.startswith("#"):
            if block_name is None or block == block_name:
                yield index, block, columns, stripped.split()
        elif in_loop and not stripped:
            in_loop = False
            columns = None


def read_star_loop_rows(star_path, block_name):
    """Return ``(columns, rows)`` for one STAR block without modifying the file.

    ``columns`` is None when the block has no loop.
    """
    lines = Path(star_path).read_text(encoding="utf-8").splitlines()
    header = None
    rows = []
    for _, block, columns, tokens in scan_star_loop_rows(lines, block_name):
        if block == block_name:
            header = columns
            rows.append(tokens)
    return header, rows

