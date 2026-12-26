import argparse
from pathlib import Path

from omegaconf import OmegaConf

BASE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def load_config(config=None, modality=None):
    cfg = OmegaConf.load(BASE_CONFIG_PATH)
    if config:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config))
    if modality:
        cfg.modality = modality
    if cfg.modality not in cfg.modalities:
        raise ValueError("Choose image, text or audio.")
    return OmegaConf.to_container(cfg, resolve=True)


def verifier_spec(ranker, kind):
    spec = {"kind": kind, "model": ranker[f"{kind}_model"]}
    if kind == "clip":
        spec["pretrained"] = ranker["clip_pretrained"]
    return spec


def server_config(kind, argv=None):
    parser = argparse.ArgumentParser(description=f"Run the {kind.upper()} verifier.")
    parser.add_argument("--config", help="Use the same YAML overrides as the explanation client.")
    cfg = load_config(parser.parse_args(argv).config)
    return verifier_spec(cfg["ranker"], kind)


def create_app(spec, **encoders):
    from flask import Flask, jsonify, request

    app = Flask(__name__)

    @app.route("/", methods=["POST"])
    def encode():
        payload = request.get_json()
        if payload.get("verifier", spec) != spec:
            return jsonify(error="Verifier configuration mismatch", verifier=spec), 409
        for modality, encoder in encoders.items():
            if modality in payload:
                return jsonify(embeddings=encoder(payload[modality]), verifier=spec)
        return jsonify(error="Missing verifier input"), 400

    return app
