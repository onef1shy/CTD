from typing import List

import numpy as np

from .global_vars import ST_CACHE_FILE, ST_URL
from .utils_general import cached_embeddings


def get_text_embeddings(texts: List[str], verifier: dict) -> np.ndarray:
    return cached_embeddings(texts, verifier, "text", ST_URL, ST_CACHE_FILE)
