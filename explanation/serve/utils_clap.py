from typing import List

import numpy as np

from .global_vars import CLAP_CACHE_FILE, CLAP_URL
from .utils_general import cached_embeddings


def get_embeddings(inputs: List[str], verifier: dict, modality: str) -> np.ndarray:
    return cached_embeddings(inputs, verifier, modality, CLAP_URL, CLAP_CACHE_FILE)
