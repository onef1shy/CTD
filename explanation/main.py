import csv
import json
import sys
from pathlib import Path

import click

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explanation.components.proposer import partition_priors, prepare_contrast, propose
from explanation.components.ranker import AudioCLAPRanker, CLIPRanker, TextSTRanker
from explanation.serve.verifier import load_config

RANKERS = {c.__name__: c for c in (CLIPRanker, TextSTRanker, AudioCLAPRanker)}


def explain_contrast(args, a, b, prior=None, run_id=0):
    modality = args["modality"]
    settings = {**args["modalities"][modality], **args["proposer"]}
    priors = partition_priors(b, prior or settings.get("partition_priors"))
    seed = args["seed"] + run_id
    a, b = prepare_contrast(a, b, priors, settings.get("num_samples"), seed)
    ranker_name = settings["ranker"]
    ranker = RANKERS[ranker_name](args["ranker"])
    candidates = propose(modality, a, b, priors, settings)
    scored = ranker.rerank_hypotheses(candidates, a, b)
    ranking = [
        {
            "rank": rank,
            "hypothesis": h["hypothesis"],
            "diff": float(h["diff"]),
            "mean_a": float(h["score1"]),
            "mean_b": float(h["score2"]),
        }
        for rank, h in enumerate(scored, start=1)
    ]
    return {
        "modality": modality,
        "model": settings["model"],
        "ranker": ranker_name,
        "verifier": ranker.verifier,
        "samples_per_group": len(b),
        "partition_prior": priors,
        "class_names": settings["class_names"],
        "candidates": candidates,
        "ranked_hypotheses": ranking,
    }


def load_data(path, args):
    groups = args["data"]
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row.get("path"):
            row["path"] = str((path.parent / row["path"]).resolve())
    a = [row for row in rows if row["group_name"] == groups["group1"]]
    b = [row for row in rows if row["group_name"] == groups["group2"]]
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    return a, b, metadata


@click.command(help="Generate and save ranked explanations for one alarm.")
@click.option("--config", type=click.Path(exists=True, dir_okay=False))
@click.option("--input", "input_csv", type=click.Path(exists=True, dir_okay=False))
@click.option("--modality", type=click.Choice(["text", "image", "audio"]))
@click.option("--output", type=click.Path(dir_okay=False))
@click.option("--num-runs", default=1, type=click.IntRange(min=1), show_default=True)
def main(config, input_csv, modality, output, num_runs):
    args = load_config(config, modality)
    data = args["data"]
    path = Path(input_csv) if input_csv else Path(data["root"]) / (data["name"] + ".csv")
    a, b, meta = load_data(path, args)
    if not args["proposer"]["class_names"] and meta.get("class_names"):
        args["proposer"]["class_names"] = meta["class_names"]
    out = Path(output) if output else path.with_suffix(".ranked.json")
    if out.resolve() in (path.resolve(), path.with_suffix(".json").resolve()):
        raise click.UsageError("Choose a separate file for the ranked output.")
    results = [explain_contrast(args, a, b, meta.get("partition_prior"), i) for i in range(num_runs)]
    payload = results[0] if num_runs == 1 else {"num_runs": num_runs, "runs": results}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    click.echo(f"Saved {out}")
    if args.get("wandb"):
        import wandb

        with wandb.init(project=args["project"], name=path.stem) as run:
            for result in results:
                run.log({"ranked_hypotheses": result["ranked_hypotheses"]})
    return payload


if __name__ == "__main__":
    main()
