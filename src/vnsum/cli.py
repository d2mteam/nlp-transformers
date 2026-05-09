"""Command line interface: ``vnsum <command> --help``."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd
import torch


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    args.run(args)


def prepare_command(args: argparse.Namespace) -> None:
    from vnsum.config import load_config
    from vnsum.data.prepare import prepare

    prepare(load_config(args.config, args.set).data, workers=args.workers)


def train_command(args: argparse.Namespace) -> None:
    from vnsum.config import load_config
    from vnsum.data.dataset import SummarizationDataset, make_loader
    from vnsum.data.prepare import TOKENIZER_FILE, split_path
    from vnsum.data.tokenizer import load_tokenizer
    from vnsum.model.seq2seq import Seq2SeqTransformer, count_parameters
    from vnsum.training.trainer import Trainer, set_seed

    config = load_config(args.config, args.set)
    if (config.run_dir / "last.pt").exists() and not args.resume:
        raise SystemExit(f"{config.run_dir} already has a run: use --resume, or --set name=...")
    # A small corpus can give fewer tokens than data.vocab_size asks for.
    tokenizer = load_tokenizer(Path(config.data.processed_dir) / TOKENIZER_FILE)
    config.model.vocab_size = tokenizer.get_vocab_size()

    train = config.train
    set_seed(train.seed)
    train_loader, val_loader = (
        make_loader(
            SummarizationDataset(split_path(config.data, split)),
            config.data,
            train.batch_size,
            shuffle=split == "train",
            seed=train.seed,
            num_workers=train.num_workers,
        )
        for split in ("train", "val")
    )
    model = Seq2SeqTransformer(config.model)
    print(f"{config.name}: {count_parameters(model):,} parameters, writing to {config.run_dir}")
    trainer = Trainer(config, model, torch.device(args.device))
    if args.resume:
        trainer.resume()
        print(f"resuming at epoch {trainer.next_epoch}")
    trainer.fit(train_loader, val_loader)


def tune_command(args: argparse.Namespace) -> None:
    """Grid search of the GTF-Penalty strengths on validation articles."""
    from vnsum.data.prepare import split_path
    from vnsum.data.segment import desegment
    from vnsum.decoding.summarizer import Summarizer
    from vnsum.evaluation.metrics import inter_distinct, intra_distinct, rouge

    summarizer = Summarizer(args.checkpoint, args.device)
    frame = pd.read_parquet(split_path(summarizer.config.data, "val")).head(args.limit)
    references = [desegment(text) for text in frame["summary"]]

    rows = []
    for base, freq in [(0.0, 0.0), *product(args.grid, args.grid)]:
        penalty = summarizer.make_penalty(freq, base) if base or freq else None
        texts = summarizer.summarize_ids(frame["article_ids"].tolist(), penalty, args.batch_size)
        scores = rouge(texts, references)
        rows.append(
            {
                "base_penalty": base,
                "freq_penalty": freq,
                "ROUGE-1": scores["rouge1"],
                "ROUGE-L": scores["rougeL"],
                "Intra-distinct": intra_distinct(texts),
                "Inter-distinct": inter_distinct(texts),
            }
        )
    table = pd.DataFrame(rows).sort_values("ROUGE-L", ascending=False)
    print(table.to_string(index=False))
    if args.output:
        table.to_csv(args.output, index=False)
        print(f"\nsaved to {args.output}")


def predict_command(args: argparse.Namespace) -> None:
    from vnsum.data.prepare import split_path
    from vnsum.decoding.summarizer import Summarizer

    summarizer = Summarizer(args.checkpoint, args.device)
    path = split_path(summarizer.config.data, args.split)
    penalty = summarizer.make_penalty(args.freq_penalty, args.base_penalty)
    predictions = summarizer.predict_split(path, penalty, args.limit, args.batch_size)
    output = args.output or Path(args.checkpoint).parent / f"predictions_{args.split}.parquet"
    predictions.to_parquet(output, index=False)
    print(f"wrote {len(predictions)} rows to {output}")


def summarize_command(args: argparse.Namespace) -> None:
    from vnsum.decoding.summarizer import Summarizer

    text = args.text or Path(args.file).read_text(encoding="utf-8")
    summarizer = Summarizer(args.checkpoint, args.device)
    penalty = summarizer.make_penalty(args.freq_penalty, args.base_penalty)
    if args.no_penalty:
        penalty = None
    print(summarizer.summarize_text(text, penalty))


def evaluate_command(args: argparse.Namespace) -> None:
    from vnsum.evaluation.metrics import evaluate_predictions

    frame, systems = load_predictions(args.predictions)
    rows = {
        system: evaluate_predictions(
            frame[system].tolist(),
            frame["reference"].tolist(),
            frame["source"].tolist(),
            with_bertscore=args.bertscore,
            ascii_rouge=args.ascii_rouge,
        )
        for system in systems
    }
    _report(pd.DataFrame.from_dict(rows, orient="index"), args.output)


def judge_command(args: argparse.Namespace) -> None:
    from vnsum.evaluation.judge import gemini_judge, run_judge, summarize_scores

    frame, systems = load_predictions(args.predictions)
    scores = run_judge(frame, systems, gemini_judge(args.model), args.samples)
    _report(summarize_scores(scores), args.output)


def convert_command(args: argparse.Namespace) -> None:
    from vnsum.config import load_config
    from vnsum.training.convert import convert_checkpoint

    config = load_config(args.config, args.set)
    output = args.output or config.run_dir / "best.pt"
    convert_checkpoint(args.checkpoint, output, config)
    print(f"wrote {output}")


def load_predictions(paths: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Join prediction files; systems are named ``<run>/greedy`` and ``<run>/penalty``."""
    merged, systems = None, []
    for path in paths:
        frame = pd.read_parquet(path)
        if merged is None:
            merged = frame[["source", "reference"]].copy()
        elif not merged["source"].equals(frame["source"]):
            raise SystemExit(f"{path} was made from other articles than {paths[0]}")
        for column in frame.columns.drop(["source", "reference"]):
            name = f"{Path(path).parent.name}/{column}"
            merged[name] = frame[column]
            systems.append(name)
    return merged, systems


def _report(table: pd.DataFrame, output: str | None) -> None:
    print(table.round(2).to_string())
    if output:
        table.to_csv(output, index_label="system")
        print(f"\nsaved to {output}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vnsum", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run, summary: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.set_defaults(run=run)
        return command

    def add_config(command: argparse.ArgumentParser) -> None:
        command.add_argument("--config", required=True, help="YAML file in configs/")
        command.add_argument(
            "--set", nargs="*", default=[], metavar="KEY=VALUE", help="e.g. train.batch_size=4"
        )

    def add_model(command: argparse.ArgumentParser) -> None:
        command.add_argument("--checkpoint", required=True, help="best.pt of a run")
        add_device(command)

    def add_penalty(command: argparse.ArgumentParser) -> None:
        for name in ("--freq-penalty", "--base-penalty"):
            command.add_argument(name, type=float, help="default: value in the training config")

    def add_device(command: argparse.ArgumentParser) -> None:
        default = "cuda" if torch.cuda.is_available() else "cpu"
        command.add_argument("--device", default=default)

    command = add("prepare", prepare_command, "segment, tag and tokenize the raw data")
    add_config(command)
    command.add_argument("--workers", type=int, default=2, help="processes for segmentation")

    command = add("train", train_command, "train one model")
    add_config(command)
    add_device(command)
    command.add_argument("--resume", action="store_true", help="continue from last.pt")

    command = add("tune", tune_command, "grid search the GTF-Penalty on validation data")
    add_model(command)
    command.add_argument("--grid", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
    command.add_argument("--limit", type=int, default=64, help="number of articles")
    command.add_argument("--batch-size", type=int)
    command.add_argument("--output", help="also save the table as CSV")

    command = add("predict", predict_command, "summarise a whole split")
    add_model(command)
    add_penalty(command)
    command.add_argument("--split", default="test", choices=["train", "val", "test"])
    command.add_argument("--limit", type=int, help="only the first N articles")
    command.add_argument("--batch-size", type=int)
    command.add_argument("--output")

    command = add("summarize", summarize_command, "summarise one article")
    add_model(command)
    add_penalty(command)
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file")
    command.add_argument("--no-penalty", action="store_true")

    command = add("evaluate", evaluate_command, "ROUGE, BLEU, diversity and BERTScore")
    command.add_argument("predictions", nargs="+", help="files written by `vnsum predict`")
    command.add_argument("--bertscore", action="store_true", help="needs the bertscore extra")
    command.add_argument("--ascii-rouge", action="store_true", help="ROUGE as in the report")
    command.add_argument("--output", help="also save the table as CSV")

    command = add("judge", judge_command, "score summaries with Gemini (needs the judge extra)")
    command.add_argument("predictions", nargs="+", help="files written by `vnsum predict`")
    command.add_argument("--model", default="gemini-3.1-flash-lite")
    command.add_argument("--samples", type=int, default=100, help="number of articles")
    command.add_argument("--output", help="also save the table as CSV")

    command = add("convert", convert_command, "import a checkpoint of the original notebooks")
    add_config(command)
    command.add_argument("--checkpoint", required=True, help="original best_checkpoint.pt")
    command.add_argument("--output", help="default: runs/<name>/best.pt")
    return parser


if __name__ == "__main__":
    main()
