#!/usr/bin/env python3
"""Train a default-initialized GPT-2 on streaming FineWeb-Edu.

Adapter policy:
  * default token/position embeddings and lm_head: LoRA
  * default other 2-D Linear/Conv1D weights: additive Kronecker (LoKr)
  * YAML can choose full, LoRA, LoHa, or LoKr per projection / glob override
  * biases and other 1-D parameters: trained directly
  * after every N optimizer updates: merge adapters into base weights, reset
    adapters (and their Adam state), then warm their LR up over 4 updates
  * reserve shuffled streaming documents for a fixed validation sample; write
    terminal metrics and periodic validation results to metrics.csv
  * optimizer steps can accumulate gradients over multiple microbatches

The token embedding and lm_head start with equal random weights, then remain
untied so YAML can choose their training modes independently. The initial
warmup applies to every trainable group.
After a periodic reset, only adapter groups warm up; directly trained biases and
normalization parameters stay at the target learning rate.
"""

from __future__ import annotations

import argparse
import csv
from fnmatch import fnmatchcase
import json
import math
import pickle
import random
import time
import uuid
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
import yaml


def factor_pair(size: int) -> tuple[int, int]:
    """Return divisors close to sqrt(size), preserving their product."""
    lower = math.isqrt(size)
    for left in range(lower, 0, -1):
        if size % left == 0:
            return left, size // left
    return 1, size


class LoRAEmbedding(nn.Module):
    """Frozen embedding plus a trainable low-rank vocabulary update."""

    def __init__(self, base: nn.Embedding, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.num_embeddings = base.num_embeddings
        self.embedding_dim = base.embedding_dim
        self.padding_idx = base.padding_idx
        self.max_norm = base.max_norm
        self.norm_type = base.norm_type
        self.scale_grad_by_freq = base.scale_grad_by_freq
        self.sparse = base.sparse
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, self.embedding_dim))
        self.lora_B = nn.Parameter(torch.zeros(self.num_embeddings, rank))
        self.reset_adapter_parameters()

    @property
    def weight(self) -> nn.Parameter:
        return self.base.weight

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def adapter_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.lora_A, self.lora_B

    @torch.no_grad()
    def merge_to_base(self) -> None:
        self.base.weight.add_(self.lora_B @ self.lora_A, alpha=self.scaling)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        base_result = self.base(input_ids)
        low_rank = F.embedding(
            input_ids,
            self.lora_B,
            padding_idx=self.padding_idx,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )
        return base_result + (low_rank @ self.lora_A) * self.scaling


class LoRALinear(nn.Module):
    """LoRA wrapper for Linear and GPT-2 Conv1D projections."""

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.transposed_weight = isinstance(base, Conv1D)
        if self.transposed_weight:
            in_features, out_features = base.weight.shape
        else:
            out_features, in_features = base.weight.shape
        self.base.weight.requires_grad_(False)
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def adapter_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.lora_A, self.lora_B

    @torch.no_grad()
    def merge_to_base(self) -> None:
        delta = self.lora_B @ self.lora_A
        if self.transposed_weight:
            delta = delta.t()
        self.base.weight.add_(delta, alpha=self.scaling)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        result = self.base(hidden_states)
        lora_result = F.linear(F.linear(hidden_states, self.lora_A), self.lora_B)
        return result + lora_result * self.scaling


class LoHaLinear(nn.Module):
    """Hadamard product of two low-rank updates for Linear/Conv1D weights."""

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.transposed_weight = isinstance(base, Conv1D)
        if self.transposed_weight:
            in_features, out_features = base.weight.shape
        else:
            out_features, in_features = base.weight.shape
        self.base.weight.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.hada_A1 = nn.Parameter(torch.empty(rank, in_features))
        self.hada_B1 = nn.Parameter(torch.zeros(out_features, rank))
        self.hada_A2 = nn.Parameter(torch.empty(rank, in_features))
        self.hada_B2 = nn.Parameter(torch.empty(out_features, rank))
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.hada_A1, a=math.sqrt(5))
        nn.init.zeros_(self.hada_B1)
        nn.init.kaiming_uniform_(self.hada_A2, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.hada_B2, a=math.sqrt(5))

    def adapter_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.hada_A1, self.hada_B1, self.hada_A2, self.hada_B2

    def delta_weight(self) -> torch.Tensor:
        first = self.hada_B1 @ self.hada_A1
        second = self.hada_B2 @ self.hada_A2
        return (first * second) * self.scaling

    @torch.no_grad()
    def merge_to_base(self) -> None:
        delta = self.delta_weight()
        if self.transposed_weight:
            delta = delta.t()
        self.base.weight.add_(delta)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        delta = self.delta_weight()
        return self.base(inputs) + F.linear(inputs, delta)


class LoKrLinear(nn.Module):
    """Frozen Linear/Conv1D weight plus a trainable Kronecker update."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.transposed_weight = isinstance(base, Conv1D)
        weight = base.weight
        self.base.weight.requires_grad_(False)

        if self.transposed_weight:
            in_features, out_features = weight.shape
        else:
            out_features, in_features = weight.shape

        self.out_a, self.out_b = factor_pair(out_features)
        self.in_a, self.in_b = factor_pair(in_features)
        self.lokr_A = nn.Parameter(torch.empty(self.out_a, self.in_a))
        self.lokr_B = nn.Parameter(torch.zeros(self.out_b, self.in_b))
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lokr_A, a=math.sqrt(5))
        nn.init.zeros_(self.lokr_B)

    def adapter_parameters(self) -> tuple[nn.Parameter, ...]:
        return self.lokr_A, self.lokr_B

    def delta_weight(self) -> torch.Tensor:
        return torch.kron(self.lokr_A, self.lokr_B)

    @torch.no_grad()
    def merge_to_base(self) -> None:
        delta = self.delta_weight()
        if self.transposed_weight:
            self.base.weight.add_(delta.t())
        else:
            self.base.weight.add_(delta)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        delta = self.delta_weight()
        return self.base(inputs) + F.linear(inputs, delta)


ADAPTER_TYPES = (LoRAEmbedding, LoRALinear, LoHaLinear, LoKrLinear)


def replace_child(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parent_name, child_name = dotted_name.rsplit(".", 1) if "." in dotted_name else ("", dotted_name)
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child_name, replacement)


def normalize_adapter_mode(value: object) -> str:
    mode = str(value).lower().replace("-", "_")
    return "full" if mode in {"full", "full_rank", "fullrank"} else mode


def make_projection_adapter(mode: str, base: nn.Module, rank: int, alpha: float) -> nn.Module:
    if mode == "lora":
        return LoRALinear(base, rank, alpha)
    if mode == "loha":
        return LoHaLinear(base, rank, alpha)
    if mode == "lokr":
        return LoKrLinear(base)
    raise ValueError(f"Unsupported projection adapter mode: {mode}")


def install_adapters(model: GPT2LMHeadModel, adapter_config: dict) -> None:
    rank = int(adapter_config.get("rank", 8))
    alpha = float(adapter_config.get("alpha", 16.0))
    token_mode = normalize_adapter_mode(adapter_config.get("token_embedding", "lora"))
    position_mode = normalize_adapter_mode(adapter_config.get("position_embedding", "lora"))
    head_mode = normalize_adapter_mode(adapter_config.get("lm_head", "lora"))
    matrix_mode = normalize_adapter_mode(adapter_config.get("matrix", "lokr"))
    overrides = adapter_config.get("targets", {}) or {}
    allowed = {"full", "lora", "loha", "lokr"}
    if rank < 1:
        raise ValueError("adapters.rank must be >= 1")
    if not isinstance(overrides, dict):
        raise ValueError("adapters.targets must map module-name glob patterns to adapter types")
    for label, mode in (
        ("token_embedding", token_mode),
        ("position_embedding", position_mode),
        ("lm_head", head_mode),
        ("matrix", matrix_mode),
    ):
        if mode not in allowed:
            raise ValueError(f"adapters.{label} must be one of {sorted(allowed)}")
    for pattern, mode in overrides.items():
        if normalize_adapter_mode(mode) not in allowed:
            raise ValueError(f"Adapter override {pattern!r} must use one of {sorted(allowed)}")

    for attr, mode in (("wte", token_mode), ("wpe", position_mode)):
        base_embedding = getattr(model.transformer, attr)
        if mode == "full":
            base_embedding.weight.requires_grad_(True)
        elif mode == "lora":
            setattr(model.transformer, attr, LoRAEmbedding(base_embedding, rank, alpha))
        else:
            raise ValueError(f"Embedding mode {mode!r} is unsupported; use full or lora")

    if head_mode == "full":
        model.lm_head.weight.requires_grad_(True)
    else:
        model.lm_head = make_projection_adapter(head_mode, model.lm_head, rank, alpha)

    # The projections are HF Conv1D modules in GPT-2; compatible Linear layers
    # are supported as well. Last matching YAML glob wins.
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if not name.startswith("lm_head") and isinstance(module, (nn.Linear, Conv1D))
    ]
    for name, module in targets:
        mode = matrix_mode
        for pattern, override_mode in overrides.items():
            if fnmatchcase(name, str(pattern)):
                mode = normalize_adapter_mode(override_mode)
        if mode == "full":
            module.weight.requires_grad_(True)
        else:
            replace_child(model, name, make_projection_adapter(mode, module, rank, alpha))


def merge_and_reset_adapters(model: nn.Module) -> list[nn.Parameter]:
    adapters = [module for module in model.modules() if isinstance(module, ADAPTER_TYPES)]
    for module in adapters:
        module.merge_to_base()
    for module in adapters:
        module.reset_adapter_parameters()
    return [parameter for module in adapters for parameter in module.adapter_parameters()]


def packed_batches(
    dataset: Iterable[dict],
    tokenizer: GPT2TokenizerFast,
    text_field: str,
    block_size: int,
    microbatch_size: int,
) -> Iterator[dict[str, torch.Tensor]]:
    """Stream documents, add EOS separators, and pack them into fixed blocks."""
    token_buffer: list[int] = []
    cursor = 0
    pending: list[list[int]] = []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("The GPT-2 tokenizer must define an EOS token")

    for row in dataset:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids:
            token_buffer.extend(ids)
            token_buffer.append(eos_id)

        while len(token_buffer) - cursor >= block_size + 1:
            pending.append(token_buffer[cursor : cursor + block_size + 1])
            cursor += block_size + 1
            if len(pending) == microbatch_size:
                batch = torch.tensor(pending, dtype=torch.long)
                yield {"input_ids": batch[:, :-1], "labels": batch[:, 1:]}
                pending.clear()

        if cursor >= 100_000:
            del token_buffer[:cursor]
            cursor = 0

    if pending:
        batch = torch.tensor(pending, dtype=torch.long)
        yield {"input_ids": batch[:, :-1], "labels": batch[:, 1:]}


def choose_compute_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "fp32":
        return None
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 was requested but this GPU does not support it")
        return torch.bfloat16
    if name == "fp16":
        if device.type != "cuda":
            raise RuntimeError("fp16 autocast is only enabled for CUDA in this script")
        return torch.float16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def initialize_model_weights(model: nn.Module, init_type: str, noise_std: float) -> None:
    """Initialize 2-D weights as rectangular identity plus weak Gaussian noise."""
    normalized = init_type.lower().replace("+", "_").replace("-", "_")
    if normalized in {"default", "normal"}:
        return
    if normalized not in {"identity_noise", "identity_plus_noise"}:
        raise ValueError("model.init.type must be 'identity_noise' or 'default'")
    if noise_std < 0:
        raise ValueError("model.init.noise_std must be >= 0")

    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim != 2:
                continue
            identity = torch.eye(
                parameter.shape[0],
                parameter.shape[1],
                device=parameter.device,
                dtype=parameter.dtype,
            )
            parameter.copy_(identity + torch.randn_like(parameter) * noise_std)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> float:
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for batch in batches:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype or torch.float32,
            enabled=autocast_dtype is not None and device.type in ("cuda", "cpu"),
        ):
            logits = model(input_ids=input_ids).logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="sum",
            )
        loss_sum += loss.float().item()
        token_count += labels.numel()
    model.train()
    return loss_sum / max(token_count, 1)


def append_metrics(path: Path, row: dict[str, object], write_header: bool = False) -> None:
    fields = (
        "step",
        "tokens",
        "train_loss",
        "val_loss",
        "tokens_per_sec",
        "lr",
        "trainable_params",
        "optimizer_comm_bytes_per_step",
        "cumulative_optimizer_comm_bytes",
    )
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_pickle_log(path: Path, config: dict, metrics: list[dict[str, object]]) -> None:
    """Atomically persist the resolved YAML config and accumulated metrics."""
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump({"config": config, "metrics": metrics}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
    temporary_path.replace(path)


def set_group_learning_rates(
    optimizer: torch.optim.Optimizer,
    target_lr: float,
    initial_factor: float,
    adapter_factor: float,
) -> None:
    for group in optimizer.param_groups:
        if group["initial_warmup"]:
            factor = initial_factor
        elif group["is_adapter"]:
            factor = adapter_factor
        else:
            factor = 1.0
        group["lr"] = target_lr * factor


def main() -> None:
    default_config_path = Path(__file__).with_name("gpt2_fineweb_edu.yaml")
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=default_config_path)
    config_path, _ = bootstrap.parse_known_args()
    if not config_path.config.is_file():
        raise FileNotFoundError(f"YAML config not found: {config_path.config}")
    with config_path.config.open(encoding="utf-8") as handle:
        config_data = yaml.safe_load(handle) or {}

    model_cfg = config_data.get("model", {})
    data_cfg = config_data.get("dataset", {})
    training_cfg = config_data.get("training", {})
    optimizer_cfg = config_data.get("optimizer", {})
    validation_cfg = config_data.get("validation", {})
    logging_cfg = config_data.get("logging", {})
    adapter_cfg = config_data.get("adapters", {})
    init_cfg = model_cfg.get("init", {}) or {}
    init_type = str(init_cfg.get("type", "default"))
    init_noise_std = float(init_cfg.get("noise_std", 1e-3))
    dropout_cfg = model_cfg.get("dropout", {})
    if isinstance(dropout_cfg, (int, float)):
        dropout_values = {
            "embedding": float(dropout_cfg),
            "residual": float(dropout_cfg),
            "attention": float(dropout_cfg),
        }
    else:
        dropout_values = {
            "embedding": float(dropout_cfg.get("embedding", 0.1)),
            "residual": float(dropout_cfg.get("residual", 0.1)),
            "attention": float(dropout_cfg.get("attention", 0.1)),
        }

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=config_path.config)
    parser.add_argument("--dataset", default=data_cfg.get("name", "HuggingFaceFW/fineweb-edu"))
    parser.add_argument("--dataset-config", default=data_cfg.get("config", "sample-10BT"))
    parser.add_argument("--text-field", default=data_cfg.get("text_field", "text"))
    parser.add_argument("--tokenizer", default=model_cfg.get("tokenizer", "gpt2"))
    parser.add_argument(
        "--block-size",
        "--seq-len",
        dest="block_size",
        type=int,
        default=model_cfg.get("seq_len", model_cfg.get("block_size", 512)),
    )
    parser.add_argument(
        "--microbatch-size",
        "--batch-size",
        dest="microbatch_size",
        type=int,
        default=training_cfg.get("microbatch_size", 4),
    )
    parser.add_argument("--grad-accum", type=int, default=training_cfg.get("grad_accum", 1))
    parser.add_argument("--steps", type=int, default=training_cfg.get("steps", 1000))
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=training_cfg.get("compile", False),
        help="compile the GPT-2 module with torch.compile",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default=training_cfg.get("compile_mode", "default"),
    )
    parser.add_argument("--learning-rate", type=float, default=optimizer_cfg.get("learning_rate", 1e-3))
    parser.add_argument("--warmup-steps", type=int, default=training_cfg.get("warmup_steps", 4))
    parser.add_argument("--merge-every", type=int, default=training_cfg.get("merge_every", 40))
    parser.add_argument(
        "--adapter-rank", "--lora-rank", dest="adapter_rank", type=int, default=adapter_cfg.get("rank", 8)
    )
    parser.add_argument(
        "--adapter-alpha", "--lora-alpha", dest="adapter_alpha", type=float, default=adapter_cfg.get("alpha", 16.0)
    )
    parser.add_argument("--weight-decay", type=float, default=optimizer_cfg.get("weight_decay", 0.01))
    parser.add_argument("--grad-clip", type=float, default=training_cfg.get("grad_clip", 1.0))
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=training_cfg.get("dtype", "auto"),
    )
    parser.add_argument("--seed", type=int, default=training_cfg.get("seed", 42))
    parser.add_argument("--log-every", type=int, default=logging_cfg.get("log_every", 10))
    parser.add_argument("--val-every", type=int, default=validation_cfg.get("every", 100))
    parser.add_argument("--val-batches", type=int, default=validation_cfg.get("batches", 8))
    parser.add_argument("--val-documents", type=int, default=validation_cfg.get("documents", 1024))
    parser.add_argument("--shuffle-buffer", type=int, default=data_cfg.get("shuffle_buffer", 10_000))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(logging_cfg.get("output_dir", "runs/gpt2-lokr-fineweb-edu")),
    )
    parser.add_argument("--pickle-name", default=logging_cfg.get("pickle_name"))
    args = parser.parse_args()
    adapter_cfg = dict(adapter_cfg)
    adapter_cfg["rank"] = args.adapter_rank
    adapter_cfg["alpha"] = args.adapter_alpha
    resolved_config = {
        "model": dict(
            model_cfg,
            tokenizer=args.tokenizer,
            seq_len=args.block_size,
            init={
                "type": init_type,
                **({"noise_std": init_noise_std} if "noise_std" in init_cfg else {}),
            },
            dropout=dropout_values,
        ),
        "dataset": dict(
            data_cfg,
            name=args.dataset,
            config=args.dataset_config,
            text_field=args.text_field,
            shuffle_buffer=args.shuffle_buffer,
        ),
        "training": {
            "microbatch_size": args.microbatch_size,
            "grad_accum": args.grad_accum,
            "steps": args.steps,
            "compile": args.compile,
            "compile_mode": args.compile_mode,
            "warmup_steps": args.warmup_steps,
            "merge_every": args.merge_every,
            "grad_clip": args.grad_clip,
            "dtype": args.dtype,
            "seed": args.seed,
        },
        "optimizer": {"learning_rate": args.learning_rate, "weight_decay": args.weight_decay},
        "adapters": adapter_cfg,
        "validation": {
            "documents": args.val_documents,
            "batches": args.val_batches,
            "every": args.val_every,
        },
        "logging": {
            "log_every": args.log_every,
            "output_dir": str(args.output_dir),
            "pickle_name": args.pickle_name,
        },
    }

    if args.block_size < 2 or args.microbatch_size < 1 or args.grad_accum < 1 or args.steps < 1:
        raise ValueError("block-size must be >= 2; microbatch-size, grad-accum, and steps must be >= 1")
    if args.warmup_steps < 1 or args.merge_every < 1 or args.adapter_rank < 1:
        raise ValueError("warmup-steps, merge-every, and adapter-rank must be >= 1")
    if args.log_every < 1 or args.val_every < 1 or args.val_batches < 1 or args.val_documents < 1:
        raise ValueError("log-every, val-every, val-batches, and val-documents must be >= 1")
    if any(not 0.0 <= value < 1.0 for value in dropout_values.values()):
        raise ValueError("model.dropout probabilities must be in [0, 1)")
    if init_noise_std < 0:
        raise ValueError("model.init.noise_std must be >= 0")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = choose_compute_dtype(args.dtype, device)

    tokenizer = GPT2TokenizerFast.from_pretrained(args.tokenizer)
    # Documents are tokenized whole before being packed into fixed seq_len blocks.
    tokenizer.model_max_length = 1_000_000_000_000
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.block_size,
        n_ctx=args.block_size,
        n_layer=int(model_cfg.get("n_layer", 12)),
        n_head=int(model_cfg.get("n_head", 12)),
        n_embd=int(model_cfg.get("n_embd", 768)),
        embd_pdrop=dropout_values["embedding"],
        resid_pdrop=dropout_values["residual"],
        attn_pdrop=dropout_values["attention"],
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=False,
        tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(config)  # architecture only; no pretrained weights
    initialize_model_weights(model, init_type, init_noise_std)
    # Preserve GPT-2's usual tied initialization while allowing independent
    # YAML policies for the token embedding and language-model head.
    with torch.no_grad():
        model.lm_head.weight.copy_(model.transformer.wte.weight)

    # Directly optimize vector parameters (including biases and LayerNorm
    # weights); freeze every original matrix before installing trainable deltas.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if parameter.ndim < 2 or name.endswith(".bias"):
            parameter.requires_grad_(True)

    install_adapters(model, adapter_cfg)
    model.to(device)
    adapter_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, ADAPTER_TYPES)
        for parameter in module.adapter_parameters()
    }
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    comm_bytes_per_step = trainable_params * 2 * 2

    # No decay for either embedding path or lm_head. Other trainable parameters,
    # including biases, use the requested AdamW weight decay.
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    no_decay_fragments = ("transformer.wte", "transformer.wpe", "lm_head")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_adapter = id(parameter) in adapter_ids
        no_decay = any(fragment in name for fragment in no_decay_fragments)
        groups.setdefault((is_adapter, no_decay), []).append(parameter)

    optimizer_groups = []
    for (is_adapter, no_decay), parameters in groups.items():
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": args.learning_rate,
                "weight_decay": 0.0 if no_decay else args.weight_decay,
                "is_adapter": is_adapter,
                "initial_warmup": True,
            }
        )
    # Initial warmup applies to all parameter classes. Later, only adapter
    # groups are warmed after their periodic merge/reset.
    optimizer = torch.optim.AdamW(optimizer_groups, lr=args.learning_rate)
    for group in optimizer.param_groups:
        group["initial_warmup"] = True

    dataset = load_dataset(
        args.dataset,
        name=args.dataset_config,
        split="train",
        streaming=True,
    )
    shuffled_stream = iter(dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer))
    validation_rows = []
    for _ in range(args.val_documents):
        try:
            validation_rows.append(next(shuffled_stream))
        except StopIteration:
            break
    validation_batches = list(
        packed_batches(
            validation_rows,
            tokenizer,
            args.text_field,
            args.block_size,
            args.microbatch_size,
        )
    )[: args.val_batches]
    if not validation_batches:
        raise RuntimeError("Could not form a validation batch; increase --val-documents.")
    batch_iterator = iter(
        packed_batches(
            shuffled_stream,
            tokenizer,
            args.text_field,
            args.block_size,
            args.microbatch_size,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    if args.pickle_name:
        pickle_name = Path(args.pickle_name)
        if pickle_name.suffix.lower() != ".pkl":
            pickle_name = pickle_name.with_suffix(".pkl") if pickle_name.suffix else pickle_name.with_name(
                pickle_name.name + ".pkl"
            )
        pickle_path = pickle_name if pickle_name.is_absolute() else args.output_dir / pickle_name
    else:
        pickle_name = Path(f"{uuid.uuid4().hex}.pkl")
        pickle_path = args.output_dir / pickle_name
    if pickle_path.resolve() == metrics_path.resolve():
        raise ValueError("pickle log path must be separate from metrics.csv")
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_config["logging"]["pickle_name"] = pickle_path.name
    metrics_path.write_text("", encoding="utf-8")
    metrics_history: list[dict[str, object]] = []
    initial_val_loss = evaluate(model, validation_batches, device, autocast_dtype)
    baseline_row = {
        "step": 0,
        "tokens": 0,
        "train_loss": "",
        "val_loss": initial_val_loss,
        "tokens_per_sec": 0.0,
        "lr": 0.0,
        "trainable_params": trainable_params,
        "optimizer_comm_bytes_per_step": comm_bytes_per_step,
        "cumulative_optimizer_comm_bytes": 0,
    }
    append_metrics(metrics_path, baseline_row, write_header=True)
    metrics_history.append(baseline_row)
    save_pickle_log(pickle_path, resolved_config, metrics_history)
    print(
        f"step=0 tokens=0 train_loss=- val_loss={initial_val_loss:.4f} tokens/s=0.0 "
        f"trainable_params={trainable_params:,} comm={comm_bytes_per_step / (1024 ** 2):.2f}MiB/opt-step",
        flush=True,
    )
    print(f"metrics_csv={metrics_path} metrics_pickle={pickle_path}", flush=True)

    checkpoint_model = model
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("--compile requires a PyTorch build with torch.compile")
        model = torch.compile(model, mode=args.compile_mode)
        print(f"torch.compile enabled (mode={args.compile_mode})", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(autocast_dtype == torch.float16 and device.type == "cuda"))
    adapter_warmup_left = 0
    model.train()
    tokens_seen = 0
    train_seconds = 0.0
    report_loss_token_sum = 0.0
    report_tokens = 0
    for step in range(args.steps):
        step_start = time.perf_counter()
        microbatches = []
        try:
            for _ in range(args.grad_accum):
                microbatches.append(next(batch_iterator))
        except StopIteration as exc:
            raise RuntimeError(
                "FineWeb-Edu stream ended before a complete accumulated batch was available; "
                "increase the dataset config or reduce --steps/--grad-accum."
            ) from exc
        optimizer_step_tokens = sum(batch["labels"].numel() for batch in microbatches)

        if step < args.warmup_steps:
            initial_factor = min((step + 1) / args.warmup_steps, 1.0)
            adapter_factor = initial_factor
        elif adapter_warmup_left > 0:
            adapter_factor = (args.warmup_steps - adapter_warmup_left + 1) / args.warmup_steps
            initial_factor = 1.0
        else:
            initial_factor = adapter_factor = 1.0
        for group in optimizer.param_groups:
            group["initial_warmup"] = step < args.warmup_steps
        set_group_learning_rates(optimizer, args.learning_rate, initial_factor, adapter_factor)

        optimizer.zero_grad(set_to_none=True)
        autocast_enabled = autocast_dtype is not None and device.type in ("cuda", "cpu")
        optimizer_step_loss_tensor = None
        for batch in microbatches:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            batch_token_count = labels.numel()
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype or torch.float32,
                enabled=autocast_enabled,
            ):
                logits = model(input_ids=input_ids).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

            loss_weight = batch_token_count / optimizer_step_tokens
            scaler.scale(loss * loss_weight).backward()
            token_loss = loss.detach().float() * batch_token_count
            optimizer_step_loss_tensor = (
                token_loss
                if optimizer_step_loss_tensor is None
                else optimizer_step_loss_tensor + token_loss
            )

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                args.grad_clip,
            )
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds += time.perf_counter() - step_start

        optimizer_step_loss_sum = optimizer_step_loss_tensor.item()
        tokens_seen += optimizer_step_tokens
        report_loss_token_sum += optimizer_step_loss_sum
        report_tokens += optimizer_step_tokens
        completed_steps = step + 1
        if adapter_warmup_left > 0 and step >= args.warmup_steps:
            adapter_warmup_left -= 1

        if completed_steps % args.merge_every == 0:
            reset_parameters = merge_and_reset_adapters(checkpoint_model)
            for parameter in reset_parameters:
                optimizer.state.pop(parameter, None)
            adapter_warmup_left = args.warmup_steps

        should_validate = completed_steps % args.val_every == 0 or completed_steps == args.steps
        should_log = completed_steps % args.log_every == 0 or completed_steps == args.steps
        if should_validate or should_log:
            val_loss = evaluate(model, validation_batches, device, autocast_dtype) if should_validate else ""
            current_lr = max(group["lr"] for group in optimizer.param_groups)
            mean_train_loss = report_loss_token_sum / max(report_tokens, 1)
            tokens_per_second = tokens_seen / max(train_seconds, 1e-9)
            val_text = f" val_loss={val_loss:.4f}" if should_validate else ""
            cumulative_comm_bytes = comm_bytes_per_step * completed_steps
            print(
                f"step={completed_steps}/{args.steps} tokens={tokens_seen} "
                f"loss={mean_train_loss:.4f}{val_text} "
                f"tokens/s={tokens_per_second:.1f} lr={current_lr:.2e} "
                f"trainable_params={trainable_params:,} "
                f"comm={comm_bytes_per_step / (1024 ** 2):.2f}MiB/opt-step "
                f"comm_total={cumulative_comm_bytes / (1024 ** 3):.2f}GiB",
                flush=True,
            )
            metric_row = {
                "step": completed_steps,
                "tokens": tokens_seen,
                "train_loss": mean_train_loss,
                "val_loss": val_loss,
                "tokens_per_sec": tokens_per_second,
                "lr": current_lr,
                "trainable_params": trainable_params,
                "optimizer_comm_bytes_per_step": comm_bytes_per_step,
                "cumulative_optimizer_comm_bytes": cumulative_comm_bytes,
            }
            append_metrics(metrics_path, metric_row)
            metrics_history.append(metric_row)
            save_pickle_log(pickle_path, resolved_config, metrics_history)
            report_loss_token_sum = 0.0
            report_tokens = 0

    training_args = vars(args) | {
        "config": str(args.config),
        "output_dir": str(args.output_dir),
        "adapters": adapter_cfg,
        "pickle_path": str(pickle_path),
    }
    checkpoint = {
        "model_state_dict": checkpoint_model.state_dict(),
        "model_config": checkpoint_model.config.to_dict(),
        "training_args": training_args,
        "config": resolved_config,
        "trainable_params": trainable_params,
        "optimizer_comm_bytes_per_step": comm_bytes_per_step,
        "note": "Custom LoRA/LoHa/LoKr wrapper checkpoint; load with this training script's module definitions.",
    }
    torch.save(checkpoint, args.output_dir / "final.pt")
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    with (args.output_dir / "training_args.json").open("w", encoding="utf-8") as handle:
        json.dump(checkpoint["training_args"], handle, indent=2, ensure_ascii=False)
    with (args.output_dir / "config_used.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved_config, handle, sort_keys=False, allow_unicode=True)
    print(f"Saved checkpoint to {args.output_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
