import base64
import os
from pathlib import Path

IMAGE_TYPES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif"}


def media_part(path, modality, image_detail="low"):
    if not path:
        raise ValueError(f"A local {modality} path is required for every sample.")
    file = Path(path)
    suffix = file.suffix.lower()
    if modality == "image" and suffix not in IMAGE_TYPES:
        raise ValueError(f"Unsupported image file {file}. Use JPEG, PNG, WebP or a static GIF.")
    if modality == "audio" and suffix not in (".wav", ".mp3"):
        raise ValueError(f"Unsupported audio file {file}. Use WAV or MP3.")
    data = base64.b64encode(file.read_bytes()).decode("ascii")
    if not data:
        raise ValueError(f"Empty {modality} file {file}")
    if modality == "image":
        url = f"data:image/{IMAGE_TYPES[suffix]};base64,{data}"
        return {"type": "image_url", "image_url": {"url": url, "detail": image_detail}}
    if modality == "audio":
        return {"type": "input_audio", "input_audio": {"format": suffix[1:], "data": data}}
    raise ValueError(f"Unknown media modality {modality}")


def get_llm_output(content, model):
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY to generate explanations.")
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    with OpenAI(base_url=base_url) as client:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            modalities=["text"],
            store=False,
        )
    choice = response.choices[0]
    if choice.finish_reason != "stop" or choice.message.refusal:
        raise RuntimeError(
            f"{model} did not complete the explanation (finish_reason={choice.finish_reason})."
        )
    output = choice.message.content
    if not output or not output.strip():
        raise RuntimeError(f"{model} returned no text hypotheses.")
    return output
