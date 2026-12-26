import logging
import os
from typing import List

if __package__:
    from .verifier import create_app, server_config
else:
    from verifier import create_app, server_config

SPEC = server_config("st", None if __name__ == "__main__" else [])

import numpy as np
from tqdm import trange

from sentence_transformers import SentenceTransformer
import torch

logging.basicConfig(level=logging.INFO)
BATCH_SIZE = 256
DEVICE = (
    os.environ.get("CTD_ST_DEVICE")
    or os.environ.get("CTD_DEVICE")
    or ("cuda" if torch.cuda.is_available() else "cpu")
)

model = SentenceTransformer(SPEC["model"], device=DEVICE)
model.eval()


def get_text_embeddings(texts: List[str]) -> List[List[float]]:
    embeddings = []
    for i in trange(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with torch.no_grad():
            embs = model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=min(BATCH_SIZE, len(batch)),
                show_progress_bar=False,
            )
            if i == 0:
                embeddings = embs
            else:
                embeddings = np.concatenate((embeddings, embs))
    return embeddings.tolist()


app = create_app(SPEC, text=get_text_embeddings)


if __name__ == "__main__":
    logging.info("Sentence-Transformers server is running!")
    app.run(host="127.0.0.1", port=8093, debug=False)
