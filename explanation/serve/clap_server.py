import logging
import os
from typing import List

if __package__:
    from .verifier import create_app, server_config
else:
    from verifier import create_app, server_config

SPEC = server_config("clap", None if __name__ == "__main__" else [])

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange
from transformers import AutoProcessor, ClapModel

try:
    import librosa
except ImportError:
    librosa = None

logging.basicConfig(level=logging.INFO)
BATCH_SIZE = 16
DEVICE = (
    os.environ.get("CTD_CLAP_DEVICE")
    or os.environ.get("CTD_DEVICE")
    or ("cuda" if torch.cuda.is_available() else "cpu")
)

processor = AutoProcessor.from_pretrained(SPEC["model"])
TARGET_SR = processor.feature_extractor.sampling_rate
model = ClapModel.from_pretrained(SPEC["model"]).to(DEVICE).eval()


def _load_audio(path: str) -> np.ndarray:
    if librosa is None:
        raise ImportError("librosa is required for CLAP audio loading.")
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


def get_audio_embeddings(audio_paths: List[str]) -> List[List[float]]:
    all_embeddings = []
    for i in trange(0, len(audio_paths), BATCH_SIZE):
        batch_paths = audio_paths[i : i + BATCH_SIZE]
        audios = [_load_audio(path) for path in batch_paths]
        inputs = processor.feature_extractor(
            audios,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            features = model.get_audio_features(**inputs)
            features = F.normalize(getattr(features, "pooler_output", features), dim=-1)
            all_embeddings.append(features.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0).tolist() if all_embeddings else []


def get_text_embeddings(texts: List[str]) -> List[List[float]]:
    all_embeddings = []
    for i in trange(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        inputs = processor.tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(DEVICE)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
            features = F.normalize(getattr(features, "pooler_output", features), dim=-1)
            all_embeddings.append(features.cpu().numpy())
    return np.concatenate(all_embeddings, axis=0).tolist() if all_embeddings else []


app = create_app(SPEC, text=get_text_embeddings, audio=get_audio_embeddings)


if __name__ == "__main__":
    logging.info("CLAP server is running!")
    app.run(host="127.0.0.1", port=8094, debug=False)
