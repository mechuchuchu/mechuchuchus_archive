#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BASE_CONFIG="${BASE_CONFIG:-$SCRIPT_DIR/gpt2_fp8_grad.yaml}"
RUN_ROOT="${RUN_ROOT:-$SCRIPT_DIR/runs/quant_optimizer_sweep_adamw}"
CONFIG_DIR="$RUN_ROOT/configs"
PICKLE_DIR="$RUN_ROOT/pickles"

selected_experiments=()
training_args=()
while (($# > 0)); do
  case "$1" in
    --only)
      if (($# < 2)); then
        echo "--only requires an experiment name." >&2
        exit 2
      fi
      selected_experiments+=("$2")
      shift 2
      ;;
    --only=*)
      selected_experiments+=("${1#*=}")
      shift
      ;;
    *)
      training_args+=("$1")
      shift
      ;;
  esac
done

for arg in "${training_args[@]}"; do
  case "$arg" in
    --config|--config=*|--output-dir|--output-dir=*|--pickle-name|--pickle-name=*|\
      --optimizer|--optimizer=*|--gradient-format|--gradient-format=*|\
      --fp8-format|--fp8-format=*|--gradient-accumulation-dtype|--gradient-accumulation-dtype=*|\
      --nvfp4-device|--nvfp4-device=*|--compute-dtype|--compute-dtype=*)
      echo "Sweep-controlled option cannot be overridden here: $arg" >&2
      echo "Set BASE_CONFIG/RUN_ROOT or edit the experiment matrix in this script." >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$BASE_CONFIG" ]]; then
  echo "Base config not found: $BASE_CONFIG" >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor' >/dev/null 2>&1; then
  echo "NVFP4 runs require TorchAO with NVFP4Tensor available in this Python environment." >&2
  exit 1
fi
if ! "$PYTHON_BIN" -c 'import torch; assert hasattr(torch.optim, "Muon")' >/dev/null 2>&1; then
  echo "Muon runs require a PyTorch build with torch.optim.Muon available." >&2
  exit 1
fi

mkdir -p "$CONFIG_DIR" "$PICKLE_DIR"

"$PYTHON_BIN" - "$BASE_CONFIG" "$RUN_ROOT" <<'PY'
from pathlib import Path
import sys
import yaml

base_path = Path(sys.argv[1])
run_root = Path(sys.argv[2]).resolve()
config_dir = run_root / "configs"

quantization_experiments = [
    # Unquantized BF16 compute baseline.
    ("bf16_baseline", False, [], "e4m3", False, "e5m2", [], "bf16"),
    # Isolate FP8 gradient quantization, keeping master weights unquantized.
    ("fp8_e5m2_grad_only", False, [], "e4m3", True, "e5m2", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # FP8 E4M3 weights and E5M2 gradients; lm_head weights stay unquantized.
    ("fp8_e4m3_weights_e5m2_gradients", True, ["attention", "mlp", "embedding"], "e4m3", True, "e5m2", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # NVFP4 gradients, with FP8 weight fake quantization disabled.
    ("nvfp4_grad_only", False, [], "e4m3", True, "nvfp4", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # NVFP4 gradients plus FP8 weights; lm_head remains unquantized.
    ("nvfp4_grad_fp8_weights_no_lm_head", True, ["attention", "mlp", "embedding"], "e4m3", True, "nvfp4", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # Same as above, with lm_head included in FP8 weight fake quantization.
    ("nvfp4_grad_fp8_weights_with_lm_head", True, ["attention", "mlp", "embedding", "lm_head"], "e4m3", True, "nvfp4", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # NVFP4 gradients and weights; lm_head weights stay unquantized.
    ("nvfp4_grad_nvfp4_weights_no_lm_head", True, ["attention", "mlp", "embedding"], "nvfp4", True, "nvfp4", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
    # NVFP4 gradients and weights, including lm_head weights.
    ("nvfp4_grad_nvfp4_weights_with_lm_head", True, ["attention", "mlp", "embedding", "lm_head"], "nvfp4", True, "nvfp4", ["attention", "mlp", "embedding", "lm_head", "norm", "other"], "auto"),
]

optimizers = ("adamw",)

for optimizer in optimizers:
    for short_name, weights_on, weight_groups, weight_format, gradients_on, grad_format, grad_groups, compute_dtype in quantization_experiments:
        name = f"{optimizer}_{short_name}"
        with base_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}

        config.setdefault("optimizer", {})["type"] = optimizer
        config.setdefault("training", {})["compute_dtype"] = compute_dtype
        weights = config.setdefault("fp8", {}).setdefault("weights", {})
        weights["enabled"] = weights_on
        weights["master_weights"] = True
        weights["format"] = weight_format
        weights["groups"] = weight_groups

        gradients = config["fp8"].setdefault("gradients", {})
        gradients["enabled"] = gradients_on
        gradients["format"] = grad_format
        gradients["accumulation_dtype"] = "auto"
        gradients["nvfp4_device"] = "auto"
        gradients["groups"] = grad_groups

        output_dir = run_root / name
        config.setdefault("logging", {})["output_dir"] = str(output_dir)
        config["logging"]["pickle_name"] = f"{name}.pkl"

        path = config_dir / f"{name}.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
        print(f"Prepared {name}: {path}")
PY

optimizers=(adamw)
quantization_experiments=(
  bf16_baseline
  fp8_e5m2_grad_only
  fp8_e4m3_weights_e5m2_gradients
  nvfp4_grad_only
  nvfp4_grad_fp8_weights_no_lm_head
  nvfp4_grad_fp8_weights_with_lm_head
  nvfp4_grad_nvfp4_weights_no_lm_head
  nvfp4_grad_nvfp4_weights_with_lm_head
)

experiments_to_run=("${quantization_experiments[@]}")
if ((${#selected_experiments[@]})); then
  experiments_to_run=()
  for selected in "${selected_experiments[@]}"; do
    found=false
    for available in "${quantization_experiments[@]}"; do
      if [[ "$selected" == "$available" ]]; then
        found=true
        break
      fi
    done
    if [[ "$found" != true ]]; then
      echo "Unknown experiment: $selected" >&2
      echo "Available experiments: ${quantization_experiments[*]}" >&2
      exit 2
    fi
    experiments_to_run+=("$selected")
  done
fi

for optimizer in "${optimizers[@]}"; do
  for quantization in "${experiments_to_run[@]}"; do
    name="${optimizer}_${quantization}"
    config_path="$CONFIG_DIR/$name.yaml"
    run_dir="$RUN_ROOT/$name"
    pickle_path="$run_dir/$name.pkl"

    echo
    echo "===== Starting $name ====="
    "$PYTHON_BIN" "$SCRIPT_DIR/train_gpt2_fp8_grad.py" --config "$config_path" "${training_args[@]}" --optimizer "$optimizer"

    if [[ ! -f "$pickle_path" ]]; then
      echo "Expected pickle was not created: $pickle_path" >&2
      exit 1
    fi
    cp -- "$pickle_path" "$PICKLE_DIR/$name.pkl"
    echo "Collected: $PICKLE_DIR/$name.pkl"
  done
done

echo
echo "All runs completed. Pickle files: $PICKLE_DIR"
