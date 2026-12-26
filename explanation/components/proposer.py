import re
from collections import Counter, defaultdict

import numpy as np

from ctd.sampling import matched_indices
from explanation.components import prompts
from explanation.serve.utils_llm import get_llm_output, media_part


def partition_priors(current, configured=None):
    if configured:
        scores = {str(k): float(v) for k, v in configured.items()}
    else:
        by_class = defaultdict(list)
        for row in current:
            by_class[str(row["predicted_label"])].append(float(row["partition_mf2"]))
        scores = {label: float(np.mean(values)) for label, values in by_class.items()}
    if not scores or any(not np.isfinite(v) or v < 0 for v in scores.values()):
        raise ValueError("Expected finite nonnegative partition scores.")
    total = sum(scores.values())
    return {k: v / total if total else 1.0 / len(scores) for k, v in scores.items()}


def prepare_contrast(a, b, priors, num_samples=None, seed=0):
    if not a or not b:
        raise ValueError("Both reference and current samples are required.")
    ya, yb = ([int(row["predicted_label"]) for row in group] for group in (a, b))
    if num_samples in (None, -1):
        if Counter(ya) != Counter(yb):
            raise ValueError("Unmatched input. Set proposer.num_samples to draw matched sets.")
        return a, b
    ia, ib, _ = matched_indices(ya, yb, sorted(set(yb)), priors, num_samples, rng=np.random.default_rng(seed))
    return [a[i] for i in ia], [b[i] for i in ib]


def parse_hypotheses(output, k):
    hypotheses, seen = [], set()
    for line in output.splitlines():
        factor = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if factor and factor.casefold() not in seen:
            hypotheses.append(factor)
            seen.add(factor.casefold())
        if len(hypotheses) == k:
            break
    if not hypotheses:
        raise ValueError("No candidate explanations returned.")
    return hypotheses


def class_names_for(labels, mapping):
    if not isinstance(mapping, dict):
        raise ValueError("proposer.class_names must map classifier output IDs to names.")
    names = {}
    for key, value in mapping.items():
        label = str(key)
        if label in names:
            raise ValueError(f"Duplicate predicted ID {label} in proposer.class_names.")
        if not isinstance(value, str) or not value.strip() or len(value.strip().splitlines()) != 1:
            raise ValueError(f"Expected a nonempty class name on one line for predicted ID {label}.")
        names[label] = value.strip()
    missing = {str(label) for label in labels} - names.keys()
    if missing:
        raise ValueError("Set proposer.class_names for predicted IDs " + ", ".join(sorted(missing)) + ".")
    if len({name.casefold() for name in names.values()}) != len(names):
        raise ValueError("Use distinct names for each predicted class in proposer.class_names.")
    return names


def build_content(modality, a, b, priors, settings):
    template = getattr(prompts, settings["prompt"])
    labels = {str(row["predicted_label"]) for group in (a, b) for row in group}
    names = class_names_for(labels.union(priors), settings.get("class_names", {}))
    weights = sorted(priors.items(), key=lambda item: item[1], reverse=True)
    table = "\n".join(f"  {names[str(label)]}  {weight:.4g}" for label, weight in weights)
    instruction = template.format(k=settings["num_hypotheses"], priors=table)
    content = [{"type": "text", "text": instruction}]
    for group, samples in (("A", a), ("B", b)):
        for i, sample in enumerate(samples, start=1):
            name = names[str(sample["predicted_label"])]
            text = sample.get("text") or ""
            if modality == "text" and not text.strip():
                raise ValueError(f"Missing original text in group {group}, sample {i}.")
            header = f"Group {group}, sample {i}, predicted class: {name}"
            content.append({"type": "text", "text": f"{header}\n{text}" if text else header})
            if modality != "text":
                content.append(media_part(sample.get("path"), modality, settings.get("image_detail", "low")))
    return content


def propose(modality, a, b, priors, settings):
    content = build_content(modality, a, b, priors, settings)
    output = get_llm_output(content, settings["model"])
    return parse_hypotheses(output, settings["num_hypotheses"])
