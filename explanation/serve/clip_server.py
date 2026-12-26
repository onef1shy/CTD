import logging
import os
from typing import List

if __package__:
    from .verifier import create_app, server_config
else:
    from verifier import create_app, server_config

SPEC = server_config("clip", None if __name__ == "__main__" else [])

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import trange

logging.basicConfig(level=logging.INFO)
BATCH_SIZE = 100
DEVICE = (
    os.environ.get("CTD_CLIP_DEVICE")
    or os.environ.get("CTD_DEVICE")
    or ("cuda" if torch.cuda.is_available() else "cpu")
)

(
    model,
    _,
    preprocess,
) = open_clip.create_model_and_transforms(SPEC["model"], pretrained=SPEC["pretrained"])
model = model.to(DEVICE).eval()
tokenizer = open_clip.get_tokenizer(SPEC["model"])


def get_image_embeddings(image_paths: List[str]) -> List[List[float]]:
    for i in trange(0, len(image_paths), BATCH_SIZE):
        batch = image_paths[i : i + BATCH_SIZE]
        images = torch.stack([preprocess(Image.open(img).convert("RGB")) for img in batch]).to(DEVICE)
        with torch.no_grad():
            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)
            image_features = image_features.cpu().numpy()
            if i == 0:
                embeddings = image_features
            else:
                embeddings = np.concatenate((embeddings, image_features))
    return embeddings.tolist()


def get_text_embeddings(texts: List[str]) -> List[List[float]]:
    for i in trange(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        text = tokenizer(batch).to(DEVICE)
        with torch.no_grad():
            text_features = model.encode_text(text)
            text_features = F.normalize(text_features, dim=-1)
            text_features = text_features.cpu().numpy()
            if i == 0:
                embeddings = text_features
            else:
                embeddings = np.concatenate((embeddings, text_features))
    return embeddings.tolist()


app = create_app(SPEC, text=get_text_embeddings, image=get_image_embeddings)


if __name__ == "__main__":
    logging.info("Server is running!")
    app.run(host="127.0.0.1", port=8090, debug=False)
