import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import lmdb
import numpy as np
import requests


def hash_key(key) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def get_from_cache(key: str, env: lmdb.Environment) -> Optional[str]:
    with env.begin(write=False) as txn:
        hashed_key = hash_key(key)
        value = txn.get(hashed_key.encode())
    if value:
        return value.decode()
    return None


def save_to_cache(key: str, value: str, env: lmdb.Environment):
    with env.begin(write=True) as txn:
        hashed_key = hash_key(key)
        txn.put(hashed_key.encode(), value.encode())


@lru_cache(maxsize=None)
def _embedding_cache(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    return lmdb.open(directory, map_size=int(1e11))


def cached_embeddings(inputs, verifier, modality, url, cache_path):
    cache = _embedding_cache(str(Path(cache_path).resolve()))
    vectors, missing = {}, {}
    for item in dict.fromkeys(inputs):
        key = [verifier, modality, item]
        if modality in ("image", "audio"):
            stat = Path(item).stat()
            key.extend([stat.st_mtime_ns, stat.st_size])
        key = json.dumps(key, sort_keys=True)
        cached = get_from_cache(key, cache)
        if cached is None:
            missing[item] = key
        else:
            vectors[item] = json.loads(cached)
    if missing:
        try:
            payload = {modality: list(missing), "verifier": verifier}
            response = requests.post(url, json=payload, timeout=180)
            if response.status_code == 409:
                raise RuntimeError(f"Restart the verifier at {url} with the same configuration as the client.")
            response.raise_for_status()
            result = response.json()
            if result.get("verifier") != verifier:
                raise RuntimeError(f"Expected {verifier} at {url}, received {result.get('verifier')}.")
            batch = np.asarray(result["embeddings"], dtype=float)
            if batch.ndim != 2 or len(batch) != len(missing) or not np.isfinite(batch).all():
                raise ValueError("Invalid verifier embeddings.")
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Check the {verifier['model']} verifier at {url} and its inputs.") from exc
        for (item, key), embedding in zip(missing.items(), batch.tolist()):
            vectors[item] = embedding
            save_to_cache(key, json.dumps(embedding), cache)
    return np.asarray([vectors[item] for item in inputs], dtype=float)
