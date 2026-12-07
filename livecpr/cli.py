"""Command line interface: ``livecpr download | info | query | measure | predict | evaluate``."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from livecpr.config import Config


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="YAML configuration file")
    parser.add_argument("--data-root", dest="data_root", help="dataset directory")
    parser.add_argument("--source", choices=["all", "hospital", "egoexo4d", "public"], help="recordings to use")


def _dataset(cfg: Config):
    from livecpr.data import Dataset

    return Dataset(cfg.data_root, source=cfg.source, egoexo_root=cfg.egoexo_root)


def cmd_download(args: argparse.Namespace) -> None:
    from livecpr.data import download

    path = download(args.target, videos=not args.no_videos)
    print(f"dataset downloaded to {path}")


def cmd_info(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config, data_root=args.data_root, source=args.source)
    data = _dataset(cfg)
    sources = Counter(r.source for r in data)
    print(f"{len(data)} recordings: " + ", ".join(f"{n} {s}" for s, n in sorted(sources.items())))
    print(f"{sum(len(r.streams) for r in data)} camera streams, {sum(r.duration for r in data) / 3600:.1f} h annotated")
    print(f"{sum(len(r.events) for r in data)} mistake events")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from livecpr.evaluation import Benchmark, load_predictions

    cfg = Config.load(args.config, data_root=args.data_root, source=args.source,
                      standard=args.standard, window=args.window)
    benchmark = Benchmark(_dataset(cfg), standard=cfg.standard, window=cfg.window)
    result = benchmark.evaluate(load_predictions(args.predictions), threshold=args.threshold, latency=args.latency)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
    percent = ("recall_critical", "recall_important", "recall", "precision", "ap_critical", "ap_important")
    for key in percent:
        print(f"{key:22s} {100 * result[key]:6.2f} %")
    print(f"{'reminders_per_minute':22s} {result['reminders_per_minute']:6.2f}")
    print(f"{'auroc_rate':22s} {result['auroc_rate']:6.3f}")


def cmd_query(args: argparse.Namespace) -> None:
    from livecpr.models.hf import TransformersModel
    from livecpr.pipeline import query_model

    cfg = Config.load(args.config, data_root=args.data_root, source=args.source)
    model = TransformersModel(args.model, device_map=args.device_map)
    skipped = query_model(_dataset(cfg), model, args.output, predicates=not args.no_predicates)
    if skipped:
        print(f"{len(skipped)} recordings have no local video and were skipped, e.g. {skipped[:3]}")


def cmd_measure(args: argparse.Namespace) -> None:
    from livecpr.perception import BodyPartDetector, PoseEstimator
    from livecpr.pipeline import measure

    cfg = Config.load(args.config, data_root=args.data_root, source=args.source)
    detector = BodyPartDetector(args.detector, args.device) if args.detector else None
    measure(_dataset(cfg), args.output, PoseEstimator(args.device), detector)


def cmd_predict(args: argparse.Namespace) -> None:
    from livecpr.evaluation import save_predictions
    from livecpr.pipeline import model_predictions, monitor_predictions

    cfg = Config.load(args.config, data_root=args.data_root, source=args.source)
    data = _dataset(cfg)
    if args.monitor:
        predictions = monitor_predictions(data, args.model_outputs, args.measurements)
    else:
        predictions = model_predictions(data, args.model_outputs)
    save_predictions(args.output, predictions)
    print(f"predictions for {len(predictions)} of {len(data)} recordings written to {args.output}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="livecpr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("download", help="download the dataset")
    p.add_argument("--target", default="LiveCPR", help="directory to download into")
    p.add_argument("--no-videos", action="store_true", help="annotations only")
    p.set_defaults(run=cmd_download)

    p = commands.add_parser("info", help="summarize the dataset")
    _add_common(p)
    p.set_defaults(run=cmd_info)

    p = commands.add_parser("evaluate", help="score a system's predictions")
    _add_common(p)
    p.add_argument("--predictions", required=True, help="directory with one <sid>.npz per recording")
    p.add_argument("--standard", help="standard that defines the scored items")
    p.add_argument("--window", type=float, help="response window W in seconds")
    p.add_argument("--threshold", type=float, default=0.0, help="the system's own threshold")
    p.add_argument("--latency", type=float, default=0.0, help="the system's decision latency in seconds")
    p.add_argument("--output", help="write the result as JSON")
    p.set_defaults(run=cmd_evaluate)

    p = commands.add_parser("query", help="run a multimodal model over the streams")
    _add_common(p)
    p.add_argument("--model", required=True, help="Hugging Face identifier or local directory of the model")
    p.add_argument("--output", required=True, help="directory for the model's answers")
    p.add_argument("--device-map", default="cuda", help="device map of the model, e.g. cuda or auto")
    p.add_argument("--no-predicates", action="store_true", help="correction query only (enough for the model alone)")
    p.set_defaults(run=cmd_query)

    p = commands.add_parser("measure", help="measure body motion and visibility on the videos")
    _add_common(p)
    p.add_argument("--output", required=True, help="directory for the measurements")
    p.add_argument("--detector", help="ONNX file of the body-part detector; without it, visibility is not measured")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.set_defaults(run=cmd_measure)

    p = commands.add_parser("predict", help="turn a model's answers into predictions, alone or with MONITOR")
    _add_common(p)
    p.add_argument("--model-outputs", required=True, help="directory written by `livecpr query`")
    p.add_argument("--measurements", help="directory written by `livecpr measure` (used with --monitor)")
    p.add_argument("--monitor", action="store_true", help="verify the model's answers with MONITOR")
    p.add_argument("--output", required=True, help="directory for the predictions")
    p.set_defaults(run=cmd_predict)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
