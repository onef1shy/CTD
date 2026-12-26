from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


def _key(hf, preferred, candidates, required=True):
    names = (preferred,) if preferred else candidates
    for name in names:
        if name in hf:
            return name
    if required or preferred:
        raise KeyError(f"{hf.filename} needs one of {names}")
    return None


@dataclass
class Pool:
    path: Path
    embeddings: np.ndarray
    predictions: np.ndarray
    rows: np.ndarray

    @classmethod
    def load(cls, filepath, args, labels, force_label=None):
        path = Path(filepath).resolve()
        with h5py.File(path, "r") as hf:
            e = hf[_key(hf, args.embedding_key, ("E", "embedding"))][()]
            y = hf[_key(hf, args.y_predicted_key, ("Y_predicted", "predicted_label"))][()].reshape(-1)
            original = hf[_key(hf, args.y_original_key, ("Y_original", "original_label"))][()].reshape(-1)
        if e.ndim != 2 or len(e) != len(y) or len(e) != len(original):
            raise ValueError(f"Inconsistent embedding/label shapes in {path}")
        if (
            y.dtype.kind not in "biuf"
            or not np.isfinite(y).all()
            or not np.equal(y, y.astype(np.int64)).all()
        ):
            raise ValueError(f"Expected one integer predicted class ID per row in {path}")
        y = y.astype(np.int64, copy=False)
        if force_label is not None:
            original = np.full(len(e), force_label)
        rows = np.flatnonzero(np.isin(original, labels))
        if not len(rows):
            raise ValueError(f"No eligible rows for labels {labels} in {path}")
        if len(rows) != len(e):
            e, y = e[rows], y[rows]
        return cls(path, e, y, rows)

    def raw(self, indices, args):
        if not len(indices):
            return []
        rows, order = np.unique(self.rows[indices], return_inverse=True)
        with h5py.File(self.path, "r") as hf:

            def read(name):
                if not name:
                    return [""] * len(indices)
                ds = hf[name]
                if ds.shape[0] != len(hf[_key(hf, args.embedding_key, ("E", "embedding"))]):
                    raise ValueError(f"{self.path} dataset {name} must align with E")
                values = ds.asstr(encoding="utf-8")[rows].reshape(-1)
                if len(values) != len(rows):
                    raise ValueError(f"Expected one string per row in {self.path} dataset {name}")
                return values[order]

            text_key = _key(hf, args.text_key, ("text", "texts", "transcript"), args.explain == "text")
            path_key = None
            if args.explain != "text":
                aliases = ("image_path", "audio_path") if not args.explain else (f"{args.explain}_path",)
                path_key = _key(
                    hf, args.path_key, ("path", "paths", *aliases), args.explain in ("image", "audio")
                )
            texts, paths = read(text_key), read(path_key)
        output = []
        for i, text, media in zip(indices, texts, paths):
            media = media.strip()
            if (not media and not text.strip()) or (path_key and args.explain and not media):
                raise ValueError(
                    f"Missing sample in {self.path}, row {self.rows[i]}. Supply real text or media paths."
                )
            output.append(
                {
                    "source_index": int(self.rows[i]),
                    "predicted_label": int(self.predictions[i]),
                    "text": text,
                    "path": str((self.path.parent / media).resolve()) if media else "",
                }
            )
        return output


@dataclass
class Window:
    embeddings: np.ndarray
    predictions: np.ndarray
    indices: np.ndarray
    drifted: np.ndarray

    @classmethod
    def draw(cls, clean, drift, size, percent, rng):
        k = round(size * percent / 100)
        if percent and not k:
            raise ValueError("The requested nonzero drift rounds to zero examples. Increase window_size.")
        a = rng.choice(len(clean.rows), size - k, replace=True)
        b = rng.choice(len(drift.rows), k, replace=True)
        order = rng.permutation(size)
        return cls(
            np.concatenate((clean.embeddings[a], drift.embeddings[b]))[order],
            np.concatenate((clean.predictions[a], drift.predictions[b]))[order],
            np.concatenate((a, b))[order],
            order >= size - k,
        )

    def raw(self, indices, clean, drift, args):
        selected = [None] * len(indices)
        for source, pool, flag in (("new_unseen", clean, False), ("drift", drift, True)):
            positions = np.flatnonzero(self.drifted[indices] == flag)
            window_rows = indices[positions]
            samples = pool.raw(self.indices[window_rows], args)
            for pos, row, sample in zip(positions, window_rows, samples):
                selected[pos] = dict(sample, source=source, window_index=int(row))
        return selected
