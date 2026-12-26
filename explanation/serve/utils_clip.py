from typing import List

import numpy as np

from .global_vars import CLIP_CACHE_FILE, CLIP_URL
from .utils_general import cached_embeddings


def get_embeddings(inputs: List[str], verifier: dict, modality: str) -> np.ndarray:
    return cached_embeddings(inputs, verifier, modality, CLIP_URL, CLIP_CACHE_FILE)
