import zlib

import numpy as np


def keyed_rng(
    seed: int,
    *keys: str | int,
) -> np.random.Generator:
    """Random generator for one component of the analysis, derived from the
    master seed and a sequence of keys (e.g. component name, language, class,
    subsample index). Each key sequence gives an independent stream, so
    changing one component (e.g. the number of subsamples) doesn't alter any
    other.
    """
    entropy = [seed] + [
        zlib.crc32(key.encode("utf-8")) if isinstance(key, str) else key
        for key in keys
    ]
    return np.random.default_rng(np.random.SeedSequence(entropy))
