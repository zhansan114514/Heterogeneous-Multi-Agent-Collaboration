from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.agents.hf_causal_agent import HFCausalAgent
from src.basis.anchor_bank import build_default_anchor_bank
from src.basis.anchor_encoder import load_or_build_anchor_basis, sanity_check_anchor_basis
from src.methods.latent_anchor_comm import run_latent_anchor_comm
from src.methods.no_comm import run_no_comm
from src.methods.text_comm import run_text_comm
from src.tasks.hf_download import download_dataset_to_jsonl, list_downloadable_datasets
from src.tasks.gsm8k_small import load_gsm8k_small
from src.tasks.privileged_qa import load_privileged_qa
from src.tasks.registry import list_builtin_datasets, resolve_dataset_spec
from src.utils.io import ensure_dir, write_json, write_jsonl
from src.utils.logging import build_logger
from src.utils.metrics import exact_match, negative_transfer_rate, summarize_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pairwise anchor-basis latent communication.")
    parser.add_argument("--sender-model", help="Hugging Face sender model name or local path.")
    parser.add_argument("--receiver-model", help="Hugging Face receiver model name or local path.")
    parser.add_argument("--dataset", help="Built-in dataset name from the local dataset registry.")
    parser.add_argument("--dataset-path", help="Path to a custom JSONL dataset file.")
    parser.add_argument("--download-dataset", help="Supported dataset name to download from Hugging Face and use.")
    parser.add_argument("--download-config", help="Optional Hugging Face dataset config name.")
    parser.add_argument("--download-split", help="Optional Hugging Face dataset split.")
    parser.add_argument(
        "--downloaded-dataset-dir",
        default="artifacts/downloaded_datasets",
        help="Directory used to store converted downloaded datasets.",
    )
    parser.add_argument("--dataset-type", choices=("privileged_qa", "gsm8k_small"))
    parser.add_argument("--repo-root", default=".", help="Repository root used to resolve built-in dataset paths.")
    parser.add_argument("--list-datasets", action="store_true", help="List built-in datasets and exit.")
    parser.add_argument(
        "--list-downloadable-datasets",
        action="store_true",
        help="List supported downloadable datasets and exit.",
    )
    parser.add_argument("--output-dir", default="artifacts/runs/default")
    parser.add_argument("--basis-cache-dir", default="artifacts/anchors")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--basis-layers", type=int, nargs="+", default=[-1, -4, -8])
    parser.add_argument("--slot-count", type=int, default=4)
    parser.add_argument("--slot-span", type=int, default=3)
    parser.add_argument("--topk-anchor", type=int, default=8)
    parser.add_argument("--l1-lambda", type=float, default=0.01)
    parser.add_argument("--prefix-scale", type=float, default=0.5)
    parser.add_argument("--probe-tau", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--text-token-budget", type=int, default=16)
    parser.add_argument("--skip-text-comm", action="store_true")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument(
        "--negative-controls",
        nargs="*",
        default=[],
        choices=("anchor_shuffle", "random_basis", "zero_packet", "random_slot"),
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    missing_required = []
    if not args.sender_model:
        missing_required.append("--sender-model")
    if not args.receiver_model:
        missing_required.append("--receiver-model")
    source_count = sum(bool(value) for value in (args.dataset, args.dataset_path, args.download_dataset))
    if source_count == 0:
        missing_required.append("--dataset or --dataset-path or --download-dataset")
    if source_count > 1:
        raise ValueError("Use exactly one of --dataset, --dataset-path, or --download-dataset.")
    if args.dataset_path and not args.dataset_type:
        raise ValueError("--dataset-type is required when using --dataset-path.")
    if missing_required:
        raise ValueError(f"Missing required arguments: {', '.join(missing_required)}")


def _load_dataset(dataset_type: str, dataset_path: str, max_samples: int | None) -> list[Any]:
    if dataset_type == "privileged_qa":
        return load_privileged_qa(dataset_path, max_samples=max_samples)
    return load_gsm8k_small(dataset_path, max_samples=max_samples)


def _basis_cache_path(cache_dir: str, model_name: str, basis_name: str) -> Path:
    safe_name = model_name.replace("/", "__").replace(":", "_")
    return Path(cache_dir) / f"{safe_name}__{basis_name}.pt"


def main() -> None:
    args = parse_args()
    logger = build_logger()

    if args.list_datasets:
        for dataset_spec in list_builtin_datasets():
            print(
                f"{dataset_spec.name}\t{dataset_spec.dataset_type}\t"
                f"{dataset_spec.relative_path}\t{dataset_spec.description}"
            )
        return

    if args.list_downloadable_datasets:
        for dataset_spec in list_downloadable_datasets():
            print(
                f"{dataset_spec.name}\t{dataset_spec.dataset_type}\t"
                f"{dataset_spec.hf_dataset}\t{dataset_spec.hf_config or '-'}\t"
                f"{dataset_spec.default_split}\t{dataset_spec.description}"
            )
        return

    _validate_args(args)

    output_dir = ensure_dir(args.output_dir)
    basis_cache_dir = ensure_dir(args.basis_cache_dir)
    repo_root = Path(args.repo_root)

    logger.info("Loading dataset and anchor bank.")
    dataset_name = args.dataset
    dataset_type = args.dataset_type
    dataset_path = args.dataset_path
    if dataset_name:
        dataset_spec = resolve_dataset_spec(dataset_name)
        dataset_type = dataset_spec.dataset_type
        dataset_path = str(dataset_spec.resolve_path(repo_root))
    elif args.download_dataset:
        dataset_name = args.download_dataset
        dataset_type, downloaded_path = download_dataset_to_jsonl(
            args.download_dataset,
            output_dir=args.downloaded_dataset_dir,
            split=args.download_split,
            config=args.download_config,
        )
        dataset_path = str(downloaded_path)
    dataset = _load_dataset(dataset_type, dataset_path, args.max_samples)
    anchor_bank = build_default_anchor_bank()

    logger.info("Loading sender and receiver models.")
    sender = HFCausalAgent(args.sender_model)
    receiver = HFCausalAgent(args.receiver_model)

    logger.info("Building or loading anchor bases.")
    sender_basis = load_or_build_anchor_basis(
        sender,
        anchor_bank,
        _basis_cache_path(basis_cache_dir, sender.model_name, anchor_bank.version),
        layers=args.basis_layers,
    )
    receiver_basis = load_or_build_anchor_basis(
        receiver,
        anchor_bank,
        _basis_cache_path(basis_cache_dir, receiver.model_name, anchor_bank.version),
        layers=args.basis_layers,
    )

    basis_report = {
        "sender": sanity_check_anchor_basis(sender_basis),
        "receiver": sanity_check_anchor_basis(receiver_basis),
    }
    write_json(Path(output_dir) / "basis_report.json", basis_report)

    logger.info("Running evaluation.")
    records: list[dict[str, Any]] = []
    for sample in dataset:
        sample_runs: list[dict[str, Any]] = []

        sample_runs.append(run_no_comm(receiver, sample, max_new_tokens=args.max_new_tokens))
        sample_runs.append(
            run_latent_anchor_comm(
                sender,
                receiver,
                sample,
                sender_basis=sender_basis,
                receiver_basis=receiver_basis,
                slot_count=args.slot_count,
                slot_span=args.slot_span,
                topk_anchor=args.topk_anchor,
                l1_lambda=args.l1_lambda,
                prefix_scale=args.prefix_scale,
                probe_tau=args.probe_tau,
                max_new_tokens=args.max_new_tokens,
            )
        )

        if not args.skip_text_comm:
            sample_runs.append(
                run_text_comm(
                    sender,
                    receiver,
                    sample,
                    text_token_budget=args.text_token_budget,
                    max_new_tokens=args.max_new_tokens,
                )
            )

        if not args.skip_oracle:
            oracle_prediction = receiver.generate(sample.oracle_prompt(), max_new_tokens=args.max_new_tokens)
            sample_runs.append({"method": "Oracle", "prediction": oracle_prediction, "aux": {}})

        for control in args.negative_controls:
            sample_runs.append(
                run_latent_anchor_comm(
                    sender,
                    receiver,
                    sample,
                    sender_basis=sender_basis,
                    receiver_basis=receiver_basis,
                    slot_count=args.slot_count,
                    slot_span=args.slot_span,
                    topk_anchor=args.topk_anchor,
                    l1_lambda=args.l1_lambda,
                    prefix_scale=args.prefix_scale,
                    probe_tau=args.probe_tau,
                    max_new_tokens=args.max_new_tokens,
                    negative_control=control,
                )
            )

        for result in sample_runs:
            record = {
                "sample_id": sample.sample_id,
                "method": result["method"],
                "prediction": result["prediction"],
                "gold_answer": sample.answer,
                "score": exact_match(result["prediction"], sample.answer),
                "dataset": dataset_name or dataset_path,
                "dataset_type": dataset_type,
                "aux": result.get("aux", {}),
            }
            records.append(record)

    logger.info("Writing records and summary.")
    write_jsonl(Path(output_dir) / "records.jsonl", records)
    summary = summarize_records(records)
    summary["negative_transfer_rate"] = negative_transfer_rate(records)
    write_json(Path(output_dir) / "summary.json", summary)
    logger.info("Done.")


if __name__ == "__main__":
    main()
