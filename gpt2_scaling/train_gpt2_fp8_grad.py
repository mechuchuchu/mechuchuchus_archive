#!/usr/bin/env python3
"""Train GPT-2 on streaming FineWeb-Edu with optional FP8 quantization.

Configured weight groups can use FP8-rounded values while keeping full-precision
master weights. Configured gradients are dynamically quantized to FP8 or NVFP4,
dequantized, and accumulated in BF16 or FP32. Muon mode uses PyTorch Muon for
2-D transformer-block weights and AdamW for all remaining parameters.
"""

from __future__ import annotations

import argparse
import csv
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
from torch.nn.utils import parametrize
from datasets import load_dataset
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
import yaml


def packed_batches(
    dataset: Iterable[dict],
    tokenizer: GPT2TokenizerFast,
    text_field: str,
    seq_len: int,
    microbatch_size: int,
) -> Iterator[dict[str, torch.Tensor]]:
    """Tokenize streamed documents, add EOS separators, and pack fixed blocks."""
    token_buffer: list[int] = []
    cursor = 0
    pending: list[list[int]] = []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("GPT-2 tokenizer must define an EOS token")

    for row in dataset:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids:
            token_buffer.extend(ids)
            token_buffer.append(eos_id)

        while len(token_buffer) - cursor >= seq_len + 1:
            pending.append(token_buffer[cursor : cursor + seq_len + 1])
            cursor += seq_len + 1
            if len(pending) == microbatch_size:
                block = torch.tensor(pending, dtype=torch.long)
                yield {"input_ids": block[:, :-1], "labels": block[:, 1:]}
                pending.clear()

        if cursor >= 100_000:
            del token_buffer[:cursor]
            cursor = 0

    if pending:
        block = torch.tensor(pending, dtype=torch.long)
        yield {"input_ids": block[:, :-1], "labels": block[:, 1:]}


def fp8_roundtrip_to_dtype(
    gradient: torch.Tensor,
    fp8_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Per-tensor dynamic-scale FP8 quantization and dequantization."""
    source = gradient.detach().float()
    fp8_max = torch.finfo(fp8_dtype).max
    scale = (source.abs().amax() / fp8_max).clamp_min(torch.finfo(torch.float32).tiny)
    quantized = (source / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return (quantized.float() * scale).to(output_dtype)


_NVFP4_FORCE_CPU = False


def get_nvfp4_tensor_type():
    try:
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    except ImportError as exc:
        raise RuntimeError(
            "NVFP4 quantization requires TorchAO with "
            "torchao.prototype.mx_formats.nvfp4_tensor.NVFP4Tensor."
        ) from exc
    return NVFP4Tensor


def nvfp4_roundtrip(
    gradient: torch.Tensor,
    output_dtype: torch.dtype,
    quant_device: str,
) -> torch.Tensor:
    """Quantize a gradient with TorchAO NVFP4, then dequantize for accumulation."""
    global _NVFP4_FORCE_CPU
    nvfp4_tensor_type = get_nvfp4_tensor_type()
    original_device = gradient.device
    element_count = gradient.numel()
    if element_count == 0:
        return gradient.detach().to(dtype=output_dtype)
    padding = (-element_count) % 16

    def roundtrip_on(device: torch.device) -> torch.Tensor:
        source = gradient.detach().reshape(-1).to(device=device, dtype=torch.float32)
        if padding:
            source = F.pad(source, (0, padding))
        source = source.reshape(1, -1).contiguous()
        # NVFP4 uses FP4 E2M1 values, E4M3 block scales, and an FP32 tensor scale.
        per_tensor_scale = source.abs().amax().clamp_min(1e-30) / (448.0 * 6.0)
        quantized = nvfp4_tensor_type.to_nvfp4(
            source,
            block_size=16,
            per_tensor_scale=per_tensor_scale,
            is_swizzled_scales=False,
            use_triton_kernel=False,
        )
        dequantized = quantized.dequantize(torch.float32).reshape(-1)[:element_count]
        return dequantized.reshape(gradient.shape).to(device=original_device, dtype=output_dtype)

    if quant_device == "cpu":
        return roundtrip_on(torch.device("cpu"))
    if quant_device == "same":
        return roundtrip_on(original_device)
    if original_device.type == "cpu" or _NVFP4_FORCE_CPU:
        return roundtrip_on(torch.device("cpu"))
    try:
        return roundtrip_on(original_device)
    except (NotImplementedError, RuntimeError) as exc:
        _NVFP4_FORCE_CPU = True
        print(
            f"NVFP4 quantization failed on {original_device}; falling back to CPU: {exc}",
            flush=True,
        )
        return roundtrip_on(torch.device("cpu"))


def estimate_nvfp4_storage_bytes(
    parameters: Iterable[torch.Tensor],
    block_size: int = 16,
    bytes_per_value: float = 0.5625,
    bytes_per_tensor_scale: int = 4,
) -> int:
    """Estimate packed NVFP4 data and scale storage including per-parameter padding."""
    total = 0
    for parameter in parameters:
        padded_values = math.ceil(parameter.numel() / block_size) * block_size
        total += math.ceil(padded_values * bytes_per_value)
        total += bytes_per_tensor_scale
    return total


class FP8WeightFakeQuant(nn.Module):
    """Use an FP8-rounded weight in forward while retaining its master weight."""

    def __init__(self, fp8_dtype: torch.dtype):
        super().__init__()
        self.fp8_dtype = fp8_dtype

    def forward(self, master_weight: torch.Tensor) -> torch.Tensor:
        source = master_weight.float()
        fp8_max = torch.finfo(self.fp8_dtype).max
        scale = (source.abs().amax() / fp8_max).clamp_min(torch.finfo(torch.float32).tiny)
        quantized = (source / scale).clamp(-fp8_max, fp8_max).to(self.fp8_dtype)
        dequantized = (quantized.float() * scale).to(master_weight.dtype)
        # Straight-through estimator: gradients update the full-precision master.
        return master_weight + (dequantized - master_weight).detach()


class NVFP4WeightFakeQuant(nn.Module):
    """Use an NVFP4-rounded weight in forward while retaining its master weight."""

    def __init__(self, quant_device: str):
        super().__init__()
        self.quant_device = quant_device

    def forward(self, master_weight: torch.Tensor) -> torch.Tensor:
        dequantized = nvfp4_roundtrip(master_weight, master_weight.dtype, self.quant_device)
        # Straight-through estimator: gradients update the full-precision master.
        return master_weight + (dequantized - master_weight).detach()


def group_for_name(name: str) -> str:
    lowered = name.lower()
    if "wte" in lowered or "wpe" in lowered or "embedding" in lowered:
        return "embedding"
    if "lm_head" in lowered:
        return "lm_head"
    if ".attn." in lowered or ".attention." in lowered:
        return "attention"
    if ".mlp." in lowered:
        return "mlp"
    if "ln_" in lowered or "ln_f" in lowered or "layernorm" in lowered:
        return "norm"
    return "other"


def install_weight_quantization(
    model: nn.Module,
    enabled: bool,
    groups: set[str],
    weight_format: str,
    fp8_dtype: torch.dtype,
    nvfp4_device: str,
) -> set[int]:
    """Parametrize selected 2-D weights; original Parameters remain masters."""
    if not enabled:
        return set()
    quantized_parameter_ids: set[int] = set()
    supported = (nn.Embedding, nn.Linear, Conv1D)
    for module_name, module in list(model.named_modules()):
        if group_for_name(module_name) not in groups or not isinstance(module, supported):
            continue
        master = module.weight
        if master.ndim != 2 or parametrize.is_parametrized(module, "weight"):
            continue
        quantized_parameter_ids.add(id(master))
        quantizer = (
            FP8WeightFakeQuant(fp8_dtype)
            if weight_format in {"e4m3", "e5m2"}
            else NVFP4WeightFakeQuant(nvfp4_device)
        )
        parametrize.register_parametrization(
            module,
            "weight",
            quantizer,
        )
    return quantized_parameter_ids


def choose_compute_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "fp32":
        return None
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 compute requested, but the GPU does not support it")
        return torch.bfloat16
    if name == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    compute_dtype: torch.dtype | None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in batches:
        inputs = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=compute_dtype or torch.float32,
            enabled=compute_dtype is not None and device.type in ("cuda", "cpu"),
        ):
            logits = model(input_ids=inputs).logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="sum",
            )
        total_loss += loss.float().item()
        total_tokens += labels.numel()
    model.train()
    return total_loss / max(total_tokens, 1)


def append_metrics(path: Path, row: dict[str, object], write_header: bool = False) -> None:
    fields = (
        "step",
        "tokens",
        "train_loss",
        "val_loss",
        "tokens_per_sec",
        "optimizer",
        "trainable_params",
        "bf16_parameter_count",
        "bf16_gradient_count",
        "fp8_weight_params",
        "nvfp4_weight_params",
        "fp8_gradient_params",
        "nvfp4_gradient_params",
        "optimizer_comm_bytes_per_step",
        "cumulative_optimizer_comm_bytes",
    )
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def save_pickle_log(path: Path, config: dict, metrics: list[dict[str, object]]) -> None:
    """Atomically persist the resolved YAML config and accumulated metrics."""
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump({"config": config, "metrics": metrics}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
    temporary_path.replace(path)


def main() -> None:
    default_config = Path(__file__).with_name("gpt2_fp8_grad.yaml")
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=default_config)
    config_args, _ = bootstrap.parse_known_args()
    if not config_args.config.is_file():
        raise FileNotFoundError(f"YAML config not found: {config_args.config}")
    with config_args.config.open(encoding="utf-8") as handle:
        config_data = yaml.safe_load(handle) or {}

    model_cfg = config_data.get("model", {})
    dropout_cfg = model_cfg.get("dropout", 0.1)
    if isinstance(dropout_cfg, (int, float)):
        dropout_values = {"embedding": float(dropout_cfg), "residual": float(dropout_cfg), "attention": float(dropout_cfg)}
    else:
        dropout_values = {
            "embedding": float(dropout_cfg.get("embedding", 0.1)),
            "residual": float(dropout_cfg.get("residual", 0.1)),
            "attention": float(dropout_cfg.get("attention", 0.1)),
        }
    data_cfg = config_data.get("dataset", {})
    training_cfg = config_data.get("training", {})
    optimizer_cfg = config_data.get("optimizer", {})
    fp8_cfg = config_data.get("fp8", {})
    weight_cfg = fp8_cfg.get("weights", {})
    gradient_cfg = fp8_cfg.get("gradients", {})
    communication_cfg = config_data.get("communication", {})
    validation_cfg = config_data.get("validation", {})
    logging_cfg = config_data.get("logging", {})

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=config_args.config)
    parser.add_argument("--dataset", default=data_cfg.get("name", "HuggingFaceFW/fineweb-edu"))
    parser.add_argument("--dataset-config", default=data_cfg.get("config", "sample-10BT"))
    parser.add_argument("--text-field", default=data_cfg.get("text_field", "text"))
    parser.add_argument("--tokenizer", default=model_cfg.get("tokenizer", "gpt2"))
    parser.add_argument("--seq-len", type=int, default=model_cfg.get("seq_len", 512))
    parser.add_argument("--microbatch-size", type=int, default=training_cfg.get("microbatch_size", 2))
    parser.add_argument("--grad-accum", type=int, default=training_cfg.get("grad_accum", 8))
    parser.add_argument("--steps", type=int, default=training_cfg.get("steps", 1000), help="optimizer updates")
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
    parser.add_argument(
        "--optimizer", choices=("adamw", "muon"), default=optimizer_cfg.get("type", "adamw")
    )
    parser.add_argument("--learning-rate", type=float, default=optimizer_cfg.get("learning_rate", 1e-3))
    parser.add_argument("--muon-learning-rate", type=float, default=optimizer_cfg.get("muon_learning_rate"))
    parser.add_argument("--weight-decay", type=float, default=optimizer_cfg.get("weight_decay", 0.01))
    parser.add_argument("--muon-momentum", type=float, default=optimizer_cfg.get("muon_momentum", 0.95))
    parser.add_argument("--muon-ns-steps", type=int, default=optimizer_cfg.get("muon_ns_steps", 5))
    parser.add_argument(
        "--gradient-format",
        "--fp8-format",
        dest="gradient_format",
        choices=("e4m3", "e5m2", "nvfp4"),
        default=gradient_cfg.get("format", "e4m3"),
    )
    parser.add_argument(
        "--gradient-accumulation-dtype",
        choices=("auto", "bf16", "fp32"),
        default=gradient_cfg.get("accumulation_dtype", "auto"),
    )
    parser.add_argument(
        "--nvfp4-device",
        choices=("auto", "cpu", "same"),
        default=gradient_cfg.get("nvfp4_device", "auto"),
        help="quantize NVFP4 weights and gradients on the same device, CPU, or auto-fallback to CPU",
    )
    parser.add_argument(
        "--compute-dtype", choices=("auto", "bf16", "fp32"), default=training_cfg.get("compute_dtype", "auto")
    )
    parser.add_argument("--n-layer", type=int, default=model_cfg.get("n_layer", 12))
    parser.add_argument("--n-head", type=int, default=model_cfg.get("n_head", 12))
    parser.add_argument("--n-embd", type=int, default=model_cfg.get("n_embd", 768))
    parser.add_argument("--grad-clip", type=float, default=training_cfg.get("grad_clip", 1.0))
    parser.add_argument("--val-documents", type=int, default=validation_cfg.get("documents", 1024))
    parser.add_argument("--val-batches", type=int, default=validation_cfg.get("batches", 8))
    parser.add_argument("--val-every", type=int, default=validation_cfg.get("every", 100))
    parser.add_argument("--log-every", type=int, default=logging_cfg.get("log_every", 10))
    parser.add_argument("--shuffle-buffer", type=int, default=data_cfg.get("shuffle_buffer", 10_000))
    parser.add_argument("--seed", type=int, default=training_cfg.get("seed", 42))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(logging_cfg.get("output_dir", "runs/gpt2-fp8-grad")),
    )
    parser.add_argument("--pickle-name", default=logging_cfg.get("pickle_name"))
    args = parser.parse_args()

    weight_enabled = bool(weight_cfg.get("enabled", False))
    weight_groups = set(weight_cfg.get("groups", []))
    weight_format_name = weight_cfg.get(
        "format", args.gradient_format if args.gradient_format in {"e4m3", "e5m2"} else "e4m3"
    )
    gradient_enabled = bool(gradient_cfg.get("enabled", True))
    gradient_groups = set(gradient_cfg.get("groups", [])) if gradient_enabled else set()
    requested_accumulation_dtype = str(args.gradient_accumulation_dtype).lower()
    if requested_accumulation_dtype == "auto":
        accumulation_dtype = "fp32" if args.gradient_format == "nvfp4" else "bf16"
    else:
        accumulation_dtype = requested_accumulation_dtype
    accumulation_torch_dtype = torch.float32 if accumulation_dtype == "fp32" else torch.bfloat16
    master_weights = bool(weight_cfg.get("master_weights", True))
    communication_enabled = bool(communication_cfg.get("enabled", True))
    bf16_bytes = int(communication_cfg.get("bf16_bytes", 2))
    fp8_bytes = int(communication_cfg.get("fp8_bytes", 1))
    bf16_parameter_copies = int(communication_cfg.get("bf16_parameter_copies", 1))
    fp8_parameter_copies = int(communication_cfg.get("fp8_parameter_copies", 1))
    bf16_gradient_copies = int(communication_cfg.get("bf16_gradient_copies", 1))
    fp8_gradient_copies = int(communication_cfg.get("fp8_gradient_copies", 1))
    nvfp4_parameter_copies = int(communication_cfg.get("nvfp4_parameter_copies", 1))
    nvfp4_gradient_copies = int(communication_cfg.get("nvfp4_gradient_copies", 1))
    nvfp4_block_size = int(communication_cfg.get("nvfp4_block_size", 16))
    nvfp4_bytes_per_value = float(communication_cfg.get("nvfp4_bytes_per_value", 0.5625))
    nvfp4_tensor_scale_bytes = int(communication_cfg.get("nvfp4_tensor_scale_bytes", 4))
    resolved_config = {
        "model": {
            "tokenizer": args.tokenizer,
            "seq_len": args.seq_len,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "dropout": dropout_values,
        },
        "dataset": {
            "name": args.dataset,
            "config": args.dataset_config,
            "text_field": args.text_field,
            "shuffle_buffer": args.shuffle_buffer,
        },
        "training": {
            "microbatch_size": args.microbatch_size,
            "grad_accum": args.grad_accum,
            "steps": args.steps,
            "compile": args.compile,
            "compile_mode": args.compile_mode,
            "compute_dtype": args.compute_dtype,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
        },
        "optimizer": {
            "type": args.optimizer,
            "learning_rate": args.learning_rate,
            "muon_learning_rate": args.muon_learning_rate,
            "weight_decay": args.weight_decay,
            "muon_momentum": args.muon_momentum,
            "muon_ns_steps": args.muon_ns_steps,
        },
        "fp8": {
            "weights": {
                "enabled": weight_enabled,
                "groups": sorted(weight_groups),
                "format": weight_format_name,
                "master_weights": master_weights,
            },
            "gradients": {
                "enabled": gradient_enabled,
                "groups": sorted(gradient_groups),
                "format": args.gradient_format,
                "accumulation_dtype": accumulation_dtype,
                "nvfp4_device": args.nvfp4_device,
            },
        },
        "communication": {
            "enabled": communication_enabled,
            "bf16_bytes": bf16_bytes,
            "fp8_bytes": fp8_bytes,
            "bf16_parameter_copies": bf16_parameter_copies,
            "fp8_parameter_copies": fp8_parameter_copies,
            "nvfp4_parameter_copies": nvfp4_parameter_copies,
            "bf16_gradient_copies": bf16_gradient_copies,
            "fp8_gradient_copies": fp8_gradient_copies,
            "nvfp4_gradient_copies": nvfp4_gradient_copies,
            "nvfp4_block_size": nvfp4_block_size,
            "nvfp4_bytes_per_value": nvfp4_bytes_per_value,
            "nvfp4_tensor_scale_bytes": nvfp4_tensor_scale_bytes,
        },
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

    valid_groups = {"attention", "mlp", "embedding", "lm_head", "norm", "other"}
    unknown_groups = (weight_groups | gradient_groups) - valid_groups
    if unknown_groups:
        raise ValueError(f"Unknown quantization group(s): {sorted(unknown_groups)}")
    if args.gradient_format not in {"e4m3", "e5m2", "nvfp4"}:
        raise ValueError("fp8.gradients.format must be e4m3, e5m2, or nvfp4")
    if accumulation_dtype not in {"bf16", "fp32"}:
        raise ValueError("fp8.gradients.accumulation_dtype must be auto, bf16, or fp32")
    if args.nvfp4_device not in {"auto", "cpu", "same"}:
        raise ValueError("fp8.gradients.nvfp4_device must be auto, cpu, or same")
    if weight_enabled and not master_weights:
        raise ValueError("Quantized weight fake quantization requires master_weights: true")
    if weight_format_name not in {"e4m3", "e5m2", "nvfp4"}:
        raise ValueError("fp8.weights.format must be e4m3, e5m2, or nvfp4")

    if min(args.seq_len, args.microbatch_size, args.grad_accum, args.steps) < 1:
        raise ValueError("seq-len, microbatch-size, grad-accum, and steps must be >= 1")
    if min(args.val_documents, args.val_batches, args.val_every, args.log_every) < 1:
        raise ValueError("validation and logging counts must be >= 1")
    if args.n_layer < 1 or args.n_head < 1 or args.n_embd < 1 or args.n_embd % args.n_head:
        raise ValueError("GPT-2 dimensions must be positive and n-embd divisible by n-head")
    if any(not 0.0 <= value < 1.0 for value in dropout_values.values()):
        raise ValueError("model.dropout probabilities must be in [0, 1)")
    if min(
        bf16_bytes,
        fp8_bytes,
        bf16_parameter_copies,
        fp8_parameter_copies,
        bf16_gradient_copies,
        fp8_gradient_copies,
        nvfp4_parameter_copies,
        nvfp4_gradient_copies,
        nvfp4_block_size,
        nvfp4_tensor_scale_bytes,
    ) < 0:
        raise ValueError("communication byte widths and copy counts must be >= 0")
    if nvfp4_block_size != 16:
        raise ValueError("NVFP4 uses a fixed communication block size of 16 values")
    if nvfp4_bytes_per_value < 0:
        raise ValueError("communication.nvfp4_bytes_per_value must be >= 0")
    if gradient_enabled and gradient_groups and args.gradient_format == "nvfp4":
        get_nvfp4_tensor_type()
    if weight_enabled and weight_format_name == "nvfp4":
        get_nvfp4_tensor_type()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = choose_compute_dtype(args.compute_dtype, device)
    gradient_fp8_dtype = (
        torch.float8_e4m3fn
        if args.gradient_format == "e4m3"
        else torch.float8_e5m2 if args.gradient_format == "e5m2" else None
    )
    weight_fp8_dtype = torch.float8_e4m3fn if weight_format_name == "e4m3" else torch.float8_e5m2

    tokenizer = GPT2TokenizerFast.from_pretrained(args.tokenizer)
    tokenizer.model_max_length = 1_000_000_000_000
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.seq_len,
        n_ctx=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        embd_pdrop=dropout_values["embedding"],
        resid_pdrop=dropout_values["residual"],
        attn_pdrop=dropout_values["attention"],
        use_cache=False,
        tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(config)  # standard GPT-2 initialization, no pretrained weights
    with torch.no_grad():
        model.lm_head.weight.copy_(model.transformer.wte.weight)
    model.to(device)
    model.train()

    named_trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in named_trainable]
    group_by_param_id = {id(parameter): group_for_name(name) for name, parameter in named_trainable}
    quantized_weight_ids = install_weight_quantization(
        model,
        weight_enabled,
        weight_groups,
        weight_format_name,
        weight_fp8_dtype,
        args.nvfp4_device,
    )
    trainable_param_count = sum(parameter.numel() for parameter in trainable_params)
    fp8_weight_param_count = sum(
        parameter.numel()
        for parameter in trainable_params
        if id(parameter) in quantized_weight_ids and weight_format_name in {"e4m3", "e5m2"}
    )
    nvfp4_weight_param_count = sum(
        parameter.numel()
        for parameter in trainable_params
        if id(parameter) in quantized_weight_ids and weight_format_name == "nvfp4"
    )
    nvfp4_weight_storage_bytes = (
        estimate_nvfp4_storage_bytes(
            [parameter for parameter in trainable_params if id(parameter) in quantized_weight_ids],
            block_size=nvfp4_block_size,
            bytes_per_value=nvfp4_bytes_per_value,
            bytes_per_tensor_scale=nvfp4_tensor_scale_bytes,
        )
        if nvfp4_weight_param_count
        else 0
    )
    selected_gradient_params = [
        parameter
        for parameter in trainable_params
        if gradient_enabled and group_by_param_id[id(parameter)] in gradient_groups
    ]
    selected_gradient_param_count = sum(parameter.numel() for parameter in selected_gradient_params)
    fp8_gradient_param_count = (
        selected_gradient_param_count if args.gradient_format in {"e4m3", "e5m2"} else 0
    )
    nvfp4_gradient_param_count = (
        selected_gradient_param_count if args.gradient_format == "nvfp4" else 0
    )
    nvfp4_gradient_storage_bytes = (
        estimate_nvfp4_storage_bytes(
            selected_gradient_params,
            block_size=nvfp4_block_size,
            bytes_per_value=nvfp4_bytes_per_value,
            bytes_per_tensor_scale=nvfp4_tensor_scale_bytes,
        )
        if nvfp4_gradient_param_count
        else 0
    )
    bf16_parameter_count = trainable_param_count - fp8_weight_param_count - nvfp4_weight_param_count
    bf16_gradient_count = (
        trainable_param_count - fp8_gradient_param_count - nvfp4_gradient_param_count
    )
    if communication_enabled:
        communication_bytes_per_step = (
            bf16_parameter_copies * bf16_bytes * bf16_parameter_count
            + fp8_parameter_copies * fp8_bytes * fp8_weight_param_count
            + nvfp4_parameter_copies * nvfp4_weight_storage_bytes
            + bf16_gradient_copies * bf16_bytes * bf16_gradient_count
            + fp8_gradient_copies * fp8_bytes * fp8_gradient_param_count
            + nvfp4_gradient_copies * nvfp4_gradient_storage_bytes
        )
    else:
        communication_bytes_per_step = 0
    if args.optimizer == "adamw":
        optimizers = [
            torch.optim.AdamW(
                trainable_params,
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
        ]
    else:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Muon requested, but this PyTorch build has no torch.optim.Muon")
        muon_named = [
            (name, p)
            for name, p in named_trainable
            if p.ndim == 2 and name.startswith("transformer.h.")
        ]
        muon_ids = {id(p) for _, p in muon_named}
        adam_params = [p for _, p in named_trainable if id(p) not in muon_ids]
        if not muon_named:
            raise RuntimeError("Muon mode found no 2-D transformer-block weights")
        optimizers = [
            torch.optim.Muon(
                [p for _, p in muon_named],
                lr=args.muon_learning_rate or args.learning_rate,
                weight_decay=args.weight_decay,
                momentum=args.muon_momentum,
                ns_steps=args.muon_ns_steps,
            ),
            torch.optim.AdamW(
                adam_params,
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            ),
        ]

    gradient_accumulators = {
        id(parameter): torch.zeros_like(parameter, dtype=accumulation_torch_dtype)
        for parameter in trainable_params
    }

    checkpoint_model = model
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("--compile requires a PyTorch build with torch.compile")
        model = torch.compile(model, mode=args.compile_mode)
        print(f"torch.compile enabled (mode={args.compile_mode})", flush=True)

    dataset = load_dataset(
        args.dataset,
        name=args.dataset_config,
        split="train",
        streaming=True,
    )
    shuffled_stream = iter(dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer))
    val_rows = []
    for _ in range(args.val_documents):
        try:
            val_rows.append(next(shuffled_stream))
        except StopIteration:
            break
    val_batches = list(
        packed_batches(val_rows, tokenizer, args.text_field, args.seq_len, args.microbatch_size)
    )[: args.val_batches]
    if not val_batches:
        raise RuntimeError("Could not form a validation batch; increase --val-documents")
    train_batches = iter(
        packed_batches(shuffled_stream, tokenizer, args.text_field, args.seq_len, args.microbatch_size)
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
    initial_val_loss = evaluate(model, val_batches, device, compute_dtype)
    baseline_row = {
        "step": 0,
        "tokens": 0,
        "train_loss": "",
        "val_loss": initial_val_loss,
        "tokens_per_sec": 0.0,
        "optimizer": args.optimizer,
        "trainable_params": trainable_param_count,
        "bf16_parameter_count": bf16_parameter_count,
        "bf16_gradient_count": bf16_gradient_count,
        "fp8_weight_params": fp8_weight_param_count,
        "nvfp4_weight_params": nvfp4_weight_param_count,
        "fp8_gradient_params": fp8_gradient_param_count,
        "nvfp4_gradient_params": nvfp4_gradient_param_count,
        "optimizer_comm_bytes_per_step": communication_bytes_per_step,
        "cumulative_optimizer_comm_bytes": 0,
    }
    append_metrics(metrics_path, baseline_row, write_header=True)
    metrics_history.append(baseline_row)
    save_pickle_log(pickle_path, resolved_config, metrics_history)
    print(
        f"step=0 tokens=0 val_loss={initial_val_loss:.4f} optimizer={args.optimizer} "
        f"grad_groups={sorted(gradient_groups) if gradient_enabled else []} "
        f"grad_format={args.gradient_format} accum={accumulation_dtype} "
        f"weight_quantization={weight_format_name if weight_enabled else 'off'} "
        f"weight_groups={sorted(weight_groups) if weight_enabled else []} "
        f"trainable_params={trainable_param_count:,} "
        f"bf16_parameter_count={bf16_parameter_count:,} "
        f"bf16_gradient_count={bf16_gradient_count:,} "
        f"fp8_weight_params={fp8_weight_param_count:,} "
        f"nvfp4_weight_params={nvfp4_weight_param_count:,} "
        f"fp8_gradient_params={fp8_gradient_param_count:,} "
        f"nvfp4_gradient_params={nvfp4_gradient_param_count:,} "
        f"comm={communication_bytes_per_step:,}B/opt-step",
        flush=True,
    )
    print(f"metrics_csv={metrics_path} metrics_pickle={pickle_path}", flush=True)

    tokens_seen = 0
    train_seconds = 0.0
    report_loss_token_sum = 0.0
    report_tokens = 0
    for step in range(args.steps):
        step_start = time.perf_counter()
        microbatches = []
        try:
            for _ in range(args.grad_accum):
                microbatches.append(next(train_batches))
        except StopIteration as exc:
            raise RuntimeError(
                "FineWeb-Edu stream ended before a complete accumulated batch was available"
            ) from exc
        step_token_count = sum(batch["labels"].numel() for batch in microbatches)
        for accumulator in gradient_accumulators.values():
            accumulator.zero_()

        for batch in microbatches:
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            inputs = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            batch_tokens = labels.numel()
            with torch.autocast(
                device_type=device.type,
                dtype=compute_dtype or torch.float32,
                enabled=compute_dtype is not None and device.type in ("cuda", "cpu"),
            ):
                logits = model(input_ids=inputs).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            (loss * (batch_tokens / step_token_count)).backward()

            for parameter in trainable_params:
                if parameter.grad is not None:
                    parameter_group = group_by_param_id[id(parameter)]
                    if gradient_enabled and parameter_group in gradient_groups:
                        if args.gradient_format == "nvfp4":
                            accumulated_gradient = nvfp4_roundtrip(
                                parameter.grad,
                                accumulation_torch_dtype,
                                args.nvfp4_device,
                            )
                        else:
                            accumulated_gradient = fp8_roundtrip_to_dtype(
                                parameter.grad,
                                gradient_fp8_dtype,
                                accumulation_torch_dtype,
                            )
                    else:
                        accumulated_gradient = parameter.grad.detach().to(accumulation_torch_dtype)
                    gradient_accumulators[id(parameter)].add_(accumulated_gradient)
                    parameter.grad = None

            report_loss_token_sum += loss.detach().float().item() * batch_tokens
            report_tokens += batch_tokens

        for parameter in trainable_params:
            parameter.grad = gradient_accumulators[id(parameter)].to(dtype=parameter.dtype)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        for optimizer in optimizers:
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds += time.perf_counter() - step_start
        tokens_seen += step_token_count
        completed_steps = step + 1
        should_validate = completed_steps % args.val_every == 0 or completed_steps == args.steps
        should_log = completed_steps % args.log_every == 0 or completed_steps == args.steps
        if should_validate or should_log:
            val_loss = evaluate(model, val_batches, device, compute_dtype) if should_validate else ""
            avg_loss = report_loss_token_sum / max(report_tokens, 1)
            tokens_per_second = tokens_seen / max(train_seconds, 1e-9)
            val_text = f" val_loss={val_loss:.4f}" if should_validate else ""
            cumulative_communication_bytes = communication_bytes_per_step * completed_steps
            print(
                f"step={completed_steps}/{args.steps} tokens={tokens_seen} loss={avg_loss:.4f}"
                f"{val_text} tokens/s={tokens_per_second:.1f} optimizer={args.optimizer} "
                f"comm={communication_bytes_per_step:,}B/opt-step "
                f"comm_total={cumulative_communication_bytes:,}B",
                flush=True,
            )
            metric_row = {
                "step": completed_steps,
                "tokens": tokens_seen,
                "train_loss": avg_loss,
                "val_loss": val_loss,
                "tokens_per_sec": tokens_per_second,
                "optimizer": args.optimizer,
                "trainable_params": trainable_param_count,
                "bf16_parameter_count": bf16_parameter_count,
                "bf16_gradient_count": bf16_gradient_count,
                "fp8_weight_params": fp8_weight_param_count,
                "nvfp4_weight_params": nvfp4_weight_param_count,
                "fp8_gradient_params": fp8_gradient_param_count,
                "nvfp4_gradient_params": nvfp4_gradient_param_count,
                "optimizer_comm_bytes_per_step": communication_bytes_per_step,
                "cumulative_optimizer_comm_bytes": cumulative_communication_bytes,
            }
            append_metrics(metrics_path, metric_row)
            metrics_history.append(metric_row)
            save_pickle_log(pickle_path, resolved_config, metrics_history)
            report_loss_token_sum = 0.0
            report_tokens = 0

    training_args = vars(args) | {
        "config": str(args.config),
        "output_dir": str(args.output_dir),
        "pickle_path": str(pickle_path),
    }
    torch.save(
        {
            "model_state_dict": checkpoint_model.state_dict(),
            "model_config": checkpoint_model.config.to_dict(),
            "training_args": training_args,
            "config": resolved_config,
            "gradient_format": args.gradient_format,
            "accumulation_dtype": accumulation_dtype,
            "trainable_params": trainable_param_count,
            "fp8_weight_params": fp8_weight_param_count,
            "nvfp4_weight_params": nvfp4_weight_param_count,
            "fp8_gradient_params": fp8_gradient_param_count,
            "nvfp4_gradient_params": nvfp4_gradient_param_count,
            "optimizer_comm_bytes_per_step": communication_bytes_per_step,
        },
        args.output_dir / "final.pt",
    )
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    with (args.output_dir / "training_args.json").open("w", encoding="utf-8") as handle:
        json.dump(training_args, handle, indent=2)
    with (args.output_dir / "config_used.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved_config, handle, sort_keys=False, allow_unicode=True)
    print(f"Saved checkpoint to {args.output_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()

