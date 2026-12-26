import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ctd import CheckTwiceDetector
from detection.inputs import Pool, Window


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Unified CTD drift detection runner")
    parser.add_argument("--number_of_runs", type=int, default=5)
    parser.add_argument("--window_size", type=int, default=500)
    parser.add_argument("--number_of_windows", type=int, default=100)
    parser.add_argument("--drift_percentage", type=int, nargs="+", default=[0, 5, 10, 15, 20])

    parser.add_argument("--training_labels", type=int, nargs="+", required=True)
    parser.add_argument("--drift_labels", type=int, nargs="+", required=True)
    parser.add_argument("--force_drift_original_label", type=int, default=None)

    parser.add_argument("--batch_n_pc", type=int, default=150)
    parser.add_argument("--per_label_n_pc", type=int, default=75)
    parser.add_argument("--threshold_number_of_estimation_samples", type=int, default=10000)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--scale_quantile", type=float, default=0.99)
    parser.add_argument("--regularization_epsilon", type=float, default=1e-6)

    parser.add_argument("--train_embedding_filepath", type=str, required=True)
    parser.add_argument("--test_embedding_filepath", type=str, required=True)
    parser.add_argument("--new_unseen_embedding_filepath", type=str, required=True)
    parser.add_argument("--drift_embedding_filepath", type=str, required=True)
    parser.add_argument("--embedding_key", type=str, default=None)
    parser.add_argument("--y_original_key", type=str, default=None)
    parser.add_argument("--y_predicted_key", type=str, default=None)

    parser.add_argument("--path_key", help="HDF5 column containing original media paths")
    parser.add_argument("--text_key", help="HDF5 column containing original text")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--save_results", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--explain",
        choices=["image", "text", "audio"],
        help="Send matched samples to the proposer, verify and save ranked JSON.",
    )
    parser.add_argument("--explanation_config", help="Optional overrides for explanation/configs/base.yaml")
    parser.add_argument(
        "--save_explanation_inputs",
        action="store_true",
        help="Also save raw matched CSVs and metadata for offline replay.",
    )
    parser.add_argument("--explanation_samples", type=int, help="Samples per set (default window_size // 5)")
    parser.add_argument(
        "--max_explanation_windows",
        type=int,
        help="Optional limit across this invocation. By default process every alarm.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.number_of_runs, args.window_size, args.number_of_windows) <= 0:
        parser.error("Run count, window size and window count must be positive.")
    if any(p < 0 or p > 100 for p in args.drift_percentage) or len(set(args.drift_percentage)) != len(
        args.drift_percentage
    ):
        parser.error("Use distinct drift percentages between 0 and 100.")
    if args.explanation_samples is not None and not 0 < args.explanation_samples <= args.window_size:
        parser.error("explanation_samples must be positive and at most window_size.")
    if args.max_explanation_windows is not None and args.max_explanation_windows < 0:
        parser.error("max_explanation_windows must be nonnegative.")
    return args


def compute_hdd(accuracies):
    drift = [value for percent, value in accuracies.items() if int(percent) > 0]
    a0 = accuracies.get(0, accuracies.get("0"))
    if a0 is None or not drift:
        return None
    a_drift = float(np.mean(drift))
    return 2 * a0 * a_drift / (a0 + a_drift) if a0 + a_drift else 0.0


def summarize(runs):
    results = {}
    for p in runs[0]:
        values = [r[p]["accuracy"] for r in runs]
        results[str(p)] = {
            "accuracy_list": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "fg_rate_list": [r[p]["fg_rate"] for r in runs],
        }
    per_run = [compute_hdd({p: m["accuracy"] for p, m in r.items()}) for r in runs]
    hdd = None
    if None not in per_run:
        hdd = {
            "drift_percentages": [p for p in runs[0] if p > 0],
            "per_run": per_run,
            "mean": float(np.mean(per_run)),
            "std": float(np.std(per_run)),
            "from_mean_accuracies": compute_hdd({p: r["mean"] for p, r in results.items()}),
        }
    return {"results": results, "hdd": hdd}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def process_alarm(detector, pools, window, result, args, folder, run, percent, index, config):
    reference, clean, drift = pools
    refinement = result["refinement"]
    prior = refinement["partition_prior"]
    n = args.explanation_samples or max(1, args.window_size // 5)
    rng = np.random.default_rng([args.seed + run, 2, percent, index])
    ia, ib, counts = detector.build_matched_contrast_indices(window.predictions, prior, n, rng=rng)
    a = reference.raw(ia, args)
    b = window.raw(ib, clean, drift, args)
    stem = f"run{run + 1}_drift{percent}_window{index}"
    metadata = {
        "run_id": run,
        "window_id": index,
        "drift_percent": percent,
        "global": result["global"],
        **refinement,
        "matched_counts": counts,
        "explanation_samples": len(b),
    }
    paths = {}
    if args.save_explanation_inputs:
        if config["proposer"]["class_names"]:
            metadata["class_names"] = config["proposer"]["class_names"]
        csv_path = folder / "explanation_inputs" / f"{stem}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "group_name",
            "source",
            "source_index",
            "window_index",
            "predicted_label",
            "partition_mf2",
            "path",
            "text",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for group, samples in (("A", a), ("B", b)):
                for sample in samples:
                    label = str(sample["predicted_label"])
                    score = refinement["partition_scores"][label]["mf2"]
                    writer.writerow(
                        dict(
                            sample,
                            group_name=group,
                            partition_mf2=score,
                            source=sample.get("source", "reference"),
                        )
                    )
        write_json(csv_path.with_suffix(".json"), metadata)
        paths["input_csv"] = str(csv_path)
    if args.explain:
        from explanation.main import explain_contrast

        ranked = explain_contrast(config, a, b, prior)
        path = folder / "explanations" / f"{stem}.json"
        write_json(path, {**metadata, **ranked})
        paths["ranked_json"] = str(path)
    return paths


def evaluate_for_drift_ratio(detector, pools, percent, args, run, on_alarm=None):
    _, clean, drift = pools
    rng = np.random.default_rng([args.seed + run, 1, percent])
    alarms = 0
    for index in tqdm(range(args.number_of_windows), leave=False):
        window = Window.draw(clean, drift, args.window_size, percent, rng)
        result = detector.detect_window(window.embeddings, window.predictions)
        if result["global"]["alarm"]:
            alarms += 1
            if on_alarm is not None:
                on_alarm(window, result, index)
    rate = alarms / args.number_of_windows
    return {"accuracy": rate if percent else 1 - rate, "fg_rate": rate}


def main(argv=None):
    args = parse_args(argv)
    config = None
    if args.explain or args.save_explanation_inputs:
        from explanation.main import load_config

        config = load_config(args.explanation_config, args.explain)
        config["proposer"]["num_samples"] = None
    reference = Pool.load(args.train_embedding_filepath, args, args.training_labels)
    if args.explain and args.max_explanation_windows != 0:
        from explanation.components.proposer import class_names_for

        config["proposer"]["class_names"] = class_names_for(
            np.unique(reference.predictions), config["proposer"]["class_names"]
        )
    calibration = Pool.load(args.test_embedding_filepath, args, args.training_labels)
    clean = Pool.load(args.new_unseen_embedding_filepath, args, args.training_labels)
    drift = Pool.load(args.drift_embedding_filepath, args, args.drift_labels, args.force_drift_original_label)
    if reference.path == calibration.path or {reference.path, calibration.path} & {clean.path, drift.path}:
        raise ValueError("Use disjoint reference, calibration and stream files.")
    pools = (reference, clean, drift)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = Path(args.output_dir) / f"ctd_detection_{timestamp}"
    runs, outputs, calibrations = [], [], []
    explanation_failure = None

    for run in range(args.number_of_runs):
        seed = args.seed + run
        print(f"Run {run + 1}/{args.number_of_runs} (seed {seed})")
        np.random.seed(seed)
        detector = CheckTwiceDetector(
            alpha=args.alpha, scale_quantile=args.scale_quantile, epsilon=args.regularization_epsilon
        )
        detector.estimate_reference(
            reference.embeddings,
            reference.predictions,
            batch_n_pc=args.batch_n_pc,
            per_label_n_pc=args.per_label_n_pc,
        )
        fit = detector.calibrate(
            calibration.embeddings,
            calibration.predictions,
            args.window_size,
            n_samples=args.threshold_number_of_estimation_samples,
            replacement=True,
            rng=np.random.default_rng([seed, 0]),
        )
        calibrations.append(fit.as_dict())
        metrics = {}
        for percent in args.drift_percentage:

            def on_alarm(window, result, index):
                nonlocal explanation_failure
                if explanation_failure is not None:
                    return
                if args.max_explanation_windows is not None and len(outputs) >= args.max_explanation_windows:
                    return
                try:
                    outputs.append(
                        process_alarm(
                            detector, pools, window, result, args, folder, run, percent, index, config
                        )
                    )
                except Exception as exc:
                    location = {"run_id": run, "drift_percent": percent, "window_id": index}
                    explanation_failure = (exc, location)
                    print(
                        f"Stopped explanations at {location} ({type(exc).__name__}). Continuing detection.",
                        file=sys.stderr,
                    )

            callback = on_alarm if args.explain or args.save_explanation_inputs else None
            metrics[percent] = evaluate_for_drift_ratio(detector, pools, percent, args, run, callback)
            print(f"Drift {percent}% accuracy {metrics[percent]['accuracy']:.4f}")
        runs.append(metrics)

    summary = {
        "params": vars(args),
        **summarize(runs),
        "calibrations": calibrations,
        "explanation_outputs": outputs,
    }
    if explanation_failure is not None:
        exc, location = explanation_failure
        summary["explanation_failure"] = {**location, "error_type": type(exc).__name__}
    if summary["hdd"] is not None:
        print(f"HDD {summary['hdd']['mean']:.4f} ± {summary['hdd']['std']:.4f}")
    if args.save_results:
        path = folder.with_suffix(".json")
        write_json(path, summary)
        print(f"Saved {path}")
    if explanation_failure is not None:
        raise RuntimeError("Detection completed with incomplete explanations.") from explanation_failure[0]
    return summary


if __name__ == "__main__":
    main()
