#!/usr/bin/env python3
"""Compare GPT-2 loss across document batch sizes with BF16 gradients.

Each document is one training example, truncated to seq_len and padded as needed.
The effective batch size is always a power of two; smaller microbatches are
accumulated into one optimizer update. Full-precision master parameters are kept,
while each microbatch's gradients are rounded into BF16 accumulation buffers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import random
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
import yaml


def parse_exponent_range(value: str) -> tuple[int, int]:
    try:
        low_text, high_text = value.split("-", maxsplit=1)
        low, high = int(low_text), int(high_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("range must look like 3-8") from exc
    if low < 0 or high < low:
        raise argparse.ArgumentTypeError("range exponents must satisfy 0 <= low <= high")
    return low, high


def get_stream(args: argparse.Namespace):
    dataset = load_dataset(
        args.dataset,
        name=args.dataset_config or None,
        split="train",
        streaming=True,
    )
    return dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)


def encoded_documents(
    rows: Iterable[dict],
    tokenizer: GPT2TokenizerFast,
    text_field: str,
    seq_len: int,
) -> Iterator[dict[str, torch.Tensor]]:
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must provide EOS and padding token IDs")

    for row in rows:
        text = row.get(text_field)
        if not isinstance(text, str) or not text.strip():
            continue
        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=seq_len,
        )["input_ids"]
        if not token_ids:
            continue
        token_ids = token_ids[:seq_len] + [eos_id]
        inputs = token_ids[:-1]
        labels = token_ids[1:]
        valid_input_count = len(inputs)
        valid_label_count = len(labels)
        inputs += [pad_id] * (seq_len - len(inputs))
        labels += [-100] * (seq_len - len(labels))
        attention_mask = [1] * valid_input_count + [0] * (seq_len - valid_input_count)
        if valid_label_count == 0:
            continue
        yield {
            "input_ids": torch.tensor(inputs, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def read_valid_documents(
    dataset: Iterable[dict],
    tokenizer: GPT2TokenizerFast,
    text_field: str,
    seq_len: int,
    count: int,
) -> list[dict[str, torch.Tensor]]:
    docs = []
    for doc in encoded_documents(dataset, tokenizer, text_field, seq_len):
        docs.append(doc)
        if len(docs) >= count:
            break
    return docs


def resolve_compute_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "fp32":
        return None
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 compute requested, but the selected GPU does not support it")
        return torch.bfloat16
    if name == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def autocast_context(device: torch.device, compute_dtype: torch.dtype | None):
    enabled = compute_dtype is not None and device.type in {"cpu", "cuda"}
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=True)


def collate_documents(docs: list[dict[str, torch.Tensor]], device: torch.device):
    return {
        key: torch.stack([doc[key] for doc in docs]).to(device, non_blocking=True)
        for key in ("input_ids", "attention_mask", "labels")
    }


def loss_sum_for_batch(model, batch, device: torch.device, compute_dtype: torch.dtype | None):
    with autocast_context(device, compute_dtype):
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        ).logits
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch["labels"].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
    token_count = int(batch["labels"].ne(-100).sum().item())
    return loss_sum, token_count


def save_pickle_log(path: Path, config: dict, metrics: list[dict[str, object]]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump({"config": config, "metrics": metrics}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(path)


@torch.no_grad()
def evaluate(
    model,
    docs: list[dict[str, torch.Tensor]],
    microbatch_docs: int,
    device: torch.device,
    compute_dtype: torch.dtype | None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(docs), microbatch_docs):
        batch = collate_documents(docs[start : start + microbatch_docs], device)
        loss_sum, token_count = loss_sum_for_batch(model, batch, device, compute_dtype)
        total_loss += float(loss_sum.float().item())
        total_tokens += token_count
    model.train()
    return total_loss / max(total_tokens, 1)


def create_model(args, tokenizer, device: torch.device):
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.seq_len,
        n_ctx=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        embd_pdrop=args.dropout,
        resid_pdrop=args.dropout,
        attn_pdrop=args.dropout,
        use_cache=False,
        tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(config)
    with torch.no_grad():
        model.lm_head.weight.copy_(model.transformer.wte.weight)
    return model.to(device).train()


def create_optimizers(args, model, optimizer_name: str):
    named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in named_params]
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        return [optimizer], trainable_params

    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("Muon requested, but this PyTorch build has no torch.optim.Muon")
    muon_params = [
        p for name, p in named_params if p.ndim == 2 and name.startswith("transformer.h.")
    ]
    muon_ids = {id(p) for p in muon_params}
    adamw_params = [p for p in trainable_params if id(p) not in muon_ids]
    if not muon_params:
        raise RuntimeError("Muon found no 2-D transformer-block weights")
    optimizers = [
        torch.optim.Muon(
            muon_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            momentum=args.muon_momentum,
            ns_steps=args.muon_ns_steps,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            adamw_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        ),
    ]
    return optimizers, trainable_params


def train_one_run(
    args,
    tokenizer,
    validation_docs,
    exponent_range: tuple[int, int],
    optimizer_name: str,
    csv_writer,
    metrics_handle,
    metrics_rows: list[dict[str, object]],
    pickle_path: Path,
    run_config: dict,
    device: torch.device,
    compute_dtype: torch.dtype | None,
):
    # Reset model and stream seeds so every batch-size run starts from the same
    # initialization and sees the same shuffled training documents.
    random.seed(args.seed)
    model = create_model(args, tokenizer, device)
    optimizers, trainable_params = create_optimizers(args, model, optimizer_name)
    bf16_accumulators = {
        id(parameter): torch.zeros_like(parameter, dtype=torch.bfloat16)
        for parameter in trainable_params
    }
    shuffled = get_stream(args)
    train_iter = iter(encoded_documents(shuffled, tokenizer, args.text_field, args.seq_len))
    for _ in validation_docs:
        try:
            next(train_iter)
        except StopIteration as exc:
            raise RuntimeError("Dataset ended before the validation documents could be skipped") from exc

    seen_documents = 0
    seen_tokens = 0
    range_label = f"{exponent_range[0]}-{exponent_range[1]}"
    batch_sizes = [2**exponent for exponent in range(exponent_range[0], exponent_range[1] + 1)]
    experiment = f"range_{range_label}/{optimizer_name}/cyclic_batch_size"
    initial_val_loss = evaluate(
        model,
        validation_docs,
        args.microbatch_docs,
        device,
        compute_dtype,
    )
    row = {
        "experiment": experiment,
        "range_exponents": range_label,
        "optimizer": optimizer_name,
        "batch_size_documents": "",
        "step": 0,
        "documents_seen": 0,
        "tokens_seen": 0,
        "train_loss": "",
        "validation_loss": initial_val_loss,
        "learning_rate": args.learning_rate,
        "gradient_dtype": "bfloat16",
    }
    csv_writer.writerow(row)
    metrics_rows.append(row)
    metrics_handle.flush()
    save_pickle_log(pickle_path, run_config, metrics_rows)
    print(
        f"{experiment}: initial val_loss={initial_val_loss:.5f}",
        flush=True,
    )

    model.train()
    for step in range(1, args.steps + 1):
        batch_size = batch_sizes[(step - 1) % len(batch_sizes)]
        batch_docs = []
        for _ in range(batch_size):
            try:
                batch_docs.append(next(train_iter))
            except StopIteration as exc:
                raise RuntimeError("Training stream ended before a complete document batch was formed") from exc

        total_batch_tokens = sum(int(doc["labels"].ne(-100).sum().item()) for doc in batch_docs)
        if total_batch_tokens < 1:
            raise RuntimeError("The document batch contains no valid next-token targets")
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        for accumulator in bf16_accumulators.values():
            accumulator.zero_()

        step_loss_sum = 0.0
        for start in range(0, batch_size, args.microbatch_docs):
            docs = batch_docs[start : start + args.microbatch_docs]
            batch = collate_documents(docs, device)
            loss_sum, _ = loss_sum_for_batch(model, batch, device, compute_dtype)
            (loss_sum / total_batch_tokens).backward()
            step_loss_sum += float(loss_sum.detach().float().item())
            for parameter in trainable_params:
                if parameter.grad is not None:
                    bf16_accumulators[id(parameter)].add_(parameter.grad.detach().to(torch.bfloat16))
                    parameter.grad = None

        for parameter in trainable_params:
            parameter.grad = bf16_accumulators[id(parameter)].to(dtype=parameter.dtype)
        for optimizer in optimizers:
            optimizer.step()

        seen_documents += batch_size
        seen_tokens += total_batch_tokens
        train_loss = step_loss_sum / total_batch_tokens
        validation_loss = ""
        if step % args.eval_every == 0 or step == args.steps:
            validation_loss = evaluate(
                model,
                validation_docs,
                args.microbatch_docs,
                device,
                compute_dtype,
            )
        row = {
            "experiment": experiment,
            "range_exponents": range_label,
            "optimizer": optimizer_name,
            "batch_size_documents": batch_size,
            "step": step,
            "documents_seen": seen_documents,
            "tokens_seen": seen_tokens,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": args.learning_rate,
            "gradient_dtype": "bfloat16",
        }
        csv_writer.writerow(row)
        metrics_rows.append(row)
        metrics_handle.flush()
        save_pickle_log(pickle_path, run_config, metrics_rows)
        val_suffix = f" val_loss={validation_loss:.5f}" if validation_loss != "" else ""
        print(
            f"{experiment}: step={step}/{args.steps} docs={seen_documents} "
            f"train_loss={train_loss:.5f}{val_suffix}",
            flush=True,
        )

    del model, optimizers, trainable_params, bf16_accumulators
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=Path,
        default=script_dir / "gpt2_batch_size_loss_sweep.yaml",
    )
    config_args, _ = config_parser.parse_known_args()
    with config_args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    model_cfg = config.get("model", {})
    data_cfg = config.get("dataset", {})
    sweep_cfg = config.get("sweep", {})
    runtime_cfg = config.get("runtime", {})
    logging_cfg = config.get("logging", {})
    dropout_cfg = model_cfg.get("dropout", 0.0)
    if isinstance(dropout_cfg, dict):
        dropout_cfg = dropout_cfg.get("residual", 0.0)
    configured_ranges = [
        parse_exponent_range(str(value))
        for value in sweep_cfg.get("ranges", ["3-8", "4-9"])
    ]
    batch_size_schedule = sweep_cfg.get("batch_size_schedule", "cycle")
    if batch_size_schedule != "cycle":
        raise ValueError("sweep.batch_size_schedule must be 'cycle'")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=config_args.config)
    parser.add_argument("--ranges", nargs="+", type=parse_exponent_range, default=configured_ranges)
    parser.add_argument(
        "--optimizers",
        nargs="+",
        choices=("adamw", "muon"),
        default=sweep_cfg.get("optimizers", ["adamw", "muon"]),
    )
    parser.add_argument("--steps", type=int, default=int(sweep_cfg.get("steps", 50)))
    parser.add_argument("--microbatch-docs", type=int, default=int(sweep_cfg.get("microbatch_docs", 4)))
    parser.add_argument("--eval-every", type=int, default=int(sweep_cfg.get("eval_every", 10)))
    parser.add_argument("--val-documents", type=int, default=int(sweep_cfg.get("val_documents", 128)))
    parser.add_argument("--learning-rate", type=float, default=float(sweep_cfg.get("learning_rate", 3e-4)))
    parser.add_argument("--weight-decay", type=float, default=float(sweep_cfg.get("weight_decay", 0.01)))
    parser.add_argument("--muon-momentum", type=float, default=float(sweep_cfg.get("muon_momentum", 0.95)))
    parser.add_argument("--muon-ns-steps", type=int, default=int(sweep_cfg.get("muon_ns_steps", 5)))
    parser.add_argument("--seq-len", type=int, default=int(model_cfg.get("seq_len", 512)))
    parser.add_argument("--n-layer", type=int, default=int(model_cfg.get("n_layer", 12)))
    parser.add_argument("--n-head", type=int, default=int(model_cfg.get("n_head", 12)))
    parser.add_argument("--n-embd", type=int, default=int(model_cfg.get("n_embd", 768)))
    parser.add_argument("--dropout", type=float, default=float(dropout_cfg))
    parser.add_argument("--dataset", default=data_cfg.get("name", "HuggingFaceFW/fineweb-edu"))
    parser.add_argument("--dataset-config", default=data_cfg.get("config", "sample-10BT"))
    parser.add_argument("--text-field", default=data_cfg.get("text_field", "text"))
    parser.add_argument("--tokenizer", default=model_cfg.get("tokenizer", "gpt2"))
    parser.add_argument("--shuffle-buffer", type=int, default=int(data_cfg.get("shuffle_buffer", 10_000)))
    parser.add_argument("--seed", type=int, default=int(sweep_cfg.get("seed", 42)))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=runtime_cfg.get("device", "auto"),
    )
    parser.add_argument(
        "--compute-dtype",
        choices=("auto", "bf16", "fp32"),
        default=runtime_cfg.get("compute_dtype", "auto"),
    )
    parser.add_argument("--cpu-threads", type=int, default=int(runtime_cfg.get("cpu_threads", 4)))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(logging_cfg.get("output_dir", "runs/batch_size_loss_sweep")),
    )
    args = parser.parse_args()


    if args.steps < 1 or args.microbatch_docs < 1 or args.eval_every < 1 or args.val_documents < 1:
        raise ValueError("steps, microbatch-docs, eval-every, and val-documents must be >= 1")
    if args.seq_len < 2 or args.n_layer < 1 or args.n_head < 1 or args.n_embd < 1:
        raise ValueError("seq-len must be >= 2 and model dimensions must be positive")
    if args.n_embd % args.n_head:
        raise ValueError("n-embd must be divisible by n-head")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate must be > 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(args.cpu_threads, 1))
    compute_dtype = resolve_compute_dtype(args.compute_dtype, device)

    for low, high in args.ranges:
        if low < 0 or high < low:
            raise ValueError("Each exponent range must satisfy 0 <= low <= high")
    if not args.ranges:
        raise ValueError("At least one exponent range is required")

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_root = args.output_dir / run_stamp
    run_root.mkdir(parents=True, exist_ok=False)
    tokenizer = GPT2TokenizerFast.from_pretrained(args.tokenizer)
    tokenizer.model_max_length = 1_000_000_000_000
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    validation_docs = read_valid_documents(
        get_stream(args), tokenizer, args.text_field, args.seq_len, args.val_documents
    )
    if len(validation_docs) < args.val_documents:
        raise RuntimeError(f"Could only collect {len(validation_docs)} validation documents")

    resolved = {
        "config": str(args.config),
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "text_field": args.text_field,
        "tokenizer": args.tokenizer,
        "document_definition": "one source document, truncated to seq_len plus EOS and padded",
        "batch_size_documents": sorted(
            {2**exponent for low, high in args.ranges for exponent in range(low, high + 1)}
        ),
        "batch_size_schedule": "ascending power-of-two cycle, one batch size per optimizer step",
        "ranges_exponents": [list(pair) for pair in args.ranges],
        "optimizers": args.optimizers,
        "steps": args.steps,
        "microbatch_docs": args.microbatch_docs,
        "learning_rate": args.learning_rate,
        "muon_adjust_lr_fn": "match_rms_adamw",
        "gradient_dtype": "bfloat16 accumulation; FP32 master parameters",
        "compute_dtype": str(compute_dtype or torch.float32).replace("torch.", ""),
        "device": str(device),
        "seq_len": args.seq_len,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_embd": args.n_embd,
        "seed": args.seed,
    }
    configured_pickle_name = logging_cfg.get("pickle_name")
    if configured_pickle_name is None:
        pickle_name = f"{uuid.uuid4().hex}.pkl"
    else:
        pickle_path_part = Path(str(configured_pickle_name))
        if pickle_path_part.suffix.lower() != ".pkl":
            pickle_path_part = (
                pickle_path_part.with_suffix(".pkl")
                if pickle_path_part.suffix
                else pickle_path_part.with_name(pickle_path_part.name + ".pkl")
            )
        pickle_name = pickle_path_part.name
    pickle_path = run_root / pickle_name
    resolved["logging"] = {"pickle_name": pickle_name}
    (run_root / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    metrics_path = run_root / "losses.csv"
    metrics_rows: list[dict[str, object]] = []
    fields = (
        "experiment",
        "range_exponents",
        "optimizer",
        "batch_size_documents",
        "step",
        "documents_seen",
        "tokens_seen",
        "train_loss",
        "validation_loss",
        "learning_rate",
        "gradient_dtype",
    )
    print(f"device={device} compute_dtype={compute_dtype or torch.float32} gradient_dtype=bfloat16", flush=True)
    print(f"Loss log: {metrics_path}", flush=True)
    print(f"Pickle log: {pickle_path}", flush=True)

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_handle:
        csv_writer = csv.DictWriter(metrics_handle, fieldnames=fields)
        csv_writer.writeheader()
        metrics_handle.flush()
        for exponent_range in args.ranges:
            for optimizer_name in args.optimizers:
                train_one_run(
                    args,
                    tokenizer,
                    validation_docs,
                    exponent_range,
                    optimizer_name,
                    csv_writer,
                    metrics_handle,
                    metrics_rows,
                    pickle_path,
                    resolved,
                    device,
                    compute_dtype,
                )
    print(f"Completed. Losses saved to {metrics_path} and {pickle_path}", flush=True)


if __name__ == "__main__":
    main()

