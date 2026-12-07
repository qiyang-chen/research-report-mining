"""Bounded chunk parsing of official numeric CSV blocks inside open ZIP members."""

import io
import re

import numpy as np
import pandas as pd


def bounded_lines(member, *, max_bytes):
    """Limit both the archive member and each line, including unselected dates."""
    consumed = 0
    # ZipExtFile.readline(size) repeatedly peeks/reads through Python. A bounded
    # C-level buffer amortizes decompression calls while retaining the line cap.
    with io.BufferedReader(member, buffer_size=128 * 1024) as buffered:
        while True:
            raw = buffered.readline(64 * 1024 + 1)
            if not raw:
                return
            consumed += len(raw)
            if len(raw) > 64 * 1024 or consumed > max_bytes:
                raise ValueError('Official source exceeds its line/member byte limit.')
            yield raw.decode('utf-8-sig').strip()


def numeric_block(lines, columns, *, key_width, first_key, last_key, chunk_rows=2048, max_cells=2_000_000):
    """Read the first contiguous numeric block after its already-consumed header.

    Text is held only one chunk at a time. Numeric chunks are concatenated once.
    Dates outside the selected range are not parsed numerically, but order and
    column counts are still checked. A blank line terminates the published block.
    """
    columns = tuple(columns)
    if not columns or len(columns) > 64 or len(set(columns)) != len(columns) or any(not str(x).strip() for x in columns):
        raise ValueError('Official column names must be nonblank and unique.')
    if key_width not in (6, 8) or not 1 <= chunk_rows <= 8192 or not 1 <= max_cells <= 2_000_000:
        raise ValueError('Invalid bounded parser settings.')
    pattern = re.compile(r'^(\d{' + str(key_width) + r'})\s*,')
    previous, selected, started = None, 0, False
    pending, chunks = [], []

    def flush():
        # Six/eight digit date integers are exact in float64. One shared dtype
        # avoids constructing per-column dtype metadata for every small chunk.
        chunk = pd.read_csv(io.StringIO('\n'.join(pending)), header=None, index_col=0, dtype=np.float64)
        chunk.columns = columns
        chunks.append(chunk)
        pending.clear()

    for line in lines:
        if not line:
            if started:
                break
            continue
        match = pattern.match(line)
        if not match:
            raise ValueError('Malformed numeric row or missing separator between official source blocks.')
        started = True
        key = match.group(1)
        if previous is not None and key <= previous:
            raise ValueError('Official source dates must be ordered and unique, including across chunk boundaries.')
        previous = key
        if line.count(',') != len(columns):
            raise ValueError('Official numeric row has an unexpected column count.')
        selection_key = key[:len(first_key)]
        if first_key <= selection_key <= last_key:
            selected += 1
            if selected * len(columns) > max_cells:
                raise ValueError('Selected official data exceeds the two-million-cell limit.')
            pending.append(line)
            if len(pending) == chunk_rows:
                flush()
    if pending:
        flush()
    if not chunks:
        raise ValueError('Requested official numeric section is empty or its schema changed.')
    frame = pd.concat(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    frame.index = pd.to_datetime(frame.index.to_numpy(dtype=np.int64), format='%Y%m%d' if key_width == 8 else '%Y%m')
    frame.index.name = None
    # Parser guarantees float64 payload columns; transform in place rather than
    # retaining several whole-panel replace/percentage-conversion copies.
    values = frame.to_numpy(copy=False)
    if not values.flags.writeable:
        values = values.copy()
    values[(values == -99.99) | (values == -999.0)] = np.nan
    values /= 100
    return pd.DataFrame(values, index=frame.index, columns=columns)
