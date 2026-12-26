import numpy as np

from explanation.serve.utils_clap import get_embeddings as _get_clap_embeddings
from explanation.serve.utils_clip import get_embeddings as _get_clip_embeddings
from explanation.serve.utils_st import get_text_embeddings as _get_st_text_embeddings
from explanation.serve.verifier import verifier_spec


class Ranker:
    def __init__(self, args):
        self.verifier = verifier_spec(args, self.kind)

    def score_hypothesis(self, hypothesis, dataset):
        raise NotImplementedError

    def rerank_hypotheses(self, hypotheses, dataset1, dataset2):
        ranked = []
        for hypothesis in hypotheses:
            mean_a = float(np.mean(self.score_hypothesis(hypothesis, dataset1)))
            mean_b = float(np.mean(self.score_hypothesis(hypothesis, dataset2)))
            diff = mean_b - mean_a
            if diff > 0:
                ranked.append(dict(hypothesis=hypothesis, score1=mean_a, score2=mean_b, diff=diff))
        return sorted(ranked, key=lambda item: item["diff"], reverse=True)


class CLIPRanker(Ranker):
    kind = "clip"

    def score_hypothesis(self, hypothesis, dataset):
        features = _get_clip_embeddings([item["path"] for item in dataset], self.verifier, "image")
        query = _get_clip_embeddings([hypothesis], self.verifier, "text")
        return (features @ query.T).ravel()


class TextSTRanker(Ranker):
    kind = "st"

    def score_hypothesis(self, hypothesis, dataset):
        texts = [item["text"] for item in dataset]
        if any(not text.strip() for text in texts):
            raise ValueError("Text verification requires the original passages.")
        features = _get_st_text_embeddings(texts, self.verifier)
        query = _get_st_text_embeddings([hypothesis], self.verifier)
        return (features @ query.T).ravel()


class AudioCLAPRanker(Ranker):
    kind = "clap"

    def score_hypothesis(self, hypothesis, dataset):
        paths = [item["path"] for item in dataset]
        if not all(paths):
            raise ValueError("CLAP verification requires every original audio path.")
        features = _get_clap_embeddings(paths, self.verifier, "audio")
        query = _get_clap_embeddings([hypothesis], self.verifier, "text")
        return (features @ query.T).ravel()
