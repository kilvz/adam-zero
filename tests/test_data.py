import os
import tempfile

import numpy as np
import torch

from zerollm.data import TokenDataset


def test_batch_targets_are_unshifted():
    """The loss shift lives in ZeroLM.forward; the dataset must not shift again."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tokens.bin")
        np.arange(500, dtype=np.uint16).tofile(path)
        ds = TokenDataset(path, block_size=32)
        x, y = ds.get_batch(4, generator=torch.Generator().manual_seed(0))
        assert torch.equal(x, y)
        assert x.shape == (4, 32)


def test_batch_matches_underlying_stream():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tokens.bin")
        data = (np.arange(200) * 3 + 1).astype(np.uint16)
        data.tofile(path)
        ds = TokenDataset(path, block_size=16)
        x, _ = ds.get_batch(8, generator=torch.Generator().manual_seed(1))
        # Every row must be a contiguous run of the source token stream.
        # data[i] = 3i + 1 is injective, so recover the start index from row[0].
        for row in x.tolist():
            start = (row[0] - 1) // 3
            assert row == data[start:start + 16].tolist()
