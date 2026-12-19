"""Zero-vendor PyTorch runtime FFN suppression hooks for ParamMute.

Reproduces the exact mathematical operation of `LlamaMLP_w_act_inhibit` and
`Qwen2MLP_w_act_inhibit` from the vendored `src/transformers` fork:

    down_proj((act_fn(gate_proj(x)) * up_proj(x)) * suppression_strength)

by attaching a standard PyTorch `register_forward_pre_hook` to
`layer.mlp.down_proj` on selected decoder layers. Works out of the box with
stock Hugging Face `transformers` Llama, Qwen2, Gemma2, and Mistral models —
no custom `src/transformers` installation required.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - guarded for zero-GPU installs
    raise ImportError(
        "parammute.hooks requires PyTorch. Install with `pip install -e \".[hooks]\"`."
    ) from exc

LLAMA3_8B_LAYERS: List[int] = [19, 20, 21, 22, 23, 24, 25, 26]
QWEN25_7B_LAYERS: List[int] = [21, 22, 23, 24, 25, 26]
DEFAULT_SUPPRESSION_STRENGTH: float = 0.25

PRESET_LAYERS: Dict[str, List[int]] = {
    "llama3-8b": LLAMA3_8B_LAYERS,
    "llama-3-8b": LLAMA3_8B_LAYERS,
    "llama-3-8b-instruct": LLAMA3_8B_LAYERS,
    "meta-llama-3-8b-instruct": LLAMA3_8B_LAYERS,
    "qwen2.5-7b": QWEN25_7B_LAYERS,
    "qwen2.5-7b-instruct": QWEN25_7B_LAYERS,
    "qwen25-7b": QWEN25_7B_LAYERS,
}


def get_preset_layers(model_name_or_arch: str) -> List[int]:
    """Return a fresh copy of the paper's UA-FFN layer indices for a known model."""
    key = model_name_or_arch.strip().lower()
    if key in PRESET_LAYERS:
        return list(PRESET_LAYERS[key])
    if "qwen2.5-7b" in key or "qwen25-7b" in key or "qwen2" in key:
        return list(QWEN25_7B_LAYERS)
    if "llama-3-8b" in key or "llama3-8b" in key or "llama" in key:
        return list(LLAMA3_8B_LAYERS)
    raise ValueError(
        f"No preset UA-FFN layer indices for {model_name_or_arch!r}. "
        f"Known presets: {sorted(PRESET_LAYERS.keys())}"
    )


def _unwrap_base_model(model: nn.Module) -> nn.Module:
    """Unwrap PEFT / wrapper models until reaching the underlying HF or nn.Module."""
    current: Any = model
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "get_base_model") and callable(current.get_base_model):
            nxt = current.get_base_model()
            if nxt is not None and nxt is not current:
                current = nxt
                continue
        if hasattr(current, "base_model") and isinstance(current.base_model, nn.Module):
            inner = getattr(current.base_model, "model", current.base_model)
            if isinstance(inner, nn.Module) and inner is not current:
                current = inner
                continue
        break
    return current


def _resolve_decoder_layers(model: nn.Module) -> Sequence[nn.Module]:
    """Locate the decoder layer ModuleList on stock HF Llama/Qwen2/Gemma2/Mistral models."""
    unwrapped = _unwrap_base_model(model)

    inner_model = getattr(unwrapped, "model", None)
    if inner_model is not None and hasattr(inner_model, "layers"):
        return inner_model.layers
    if hasattr(unwrapped, "layers"):
        return unwrapped.layers

    raise AttributeError(
        f"Could not locate decoder layers (`model.model.layers` or `model.layers`) "
        f"on {type(model).__name__}. ParamMute hooks support standard decoder-only "
        "architectures (Llama, Qwen2, Gemma2, Mistral) whose layers expose `.mlp.down_proj`."
    )


def _resolve_down_proj(layer: nn.Module, layer_idx: int) -> nn.Module:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        raise AttributeError(
            f"Decoder layer {layer_idx} ({type(layer).__name__}) has no `.mlp` attribute."
        )
    down_proj = getattr(mlp, "down_proj", None)
    if down_proj is None:
        raise AttributeError(
            f"Decoder layer {layer_idx} MLP ({type(mlp).__name__}) has no `.down_proj` module."
        )
    return down_proj


class FFNSuppressionHandle:
    """Handle holding PyTorch forward pre-hooks registered for FFN suppression.

    Can be removed manually via `.remove()` or used directly as a context manager.
    """

    def __init__(
        self,
        handles: List[torch.utils.hooks.RemovableHandle],
        layer_indices: List[int],
        suppression_strength: float,
    ) -> None:
        self.handles = handles
        self.layer_indices = layer_indices
        self.suppression_strength = suppression_strength
        self._active = bool(handles)

    @property
    def active(self) -> bool:
        return self._active

    def remove(self) -> None:
        """Detach all registered PyTorch forward pre-hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._active = False

    def __enter__(self) -> "FFNSuppressionHandle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def __repr__(self) -> str:
        return (
            f"FFNSuppressionHandle(layers={self.layer_indices}, "
            f"suppression_strength={self.suppression_strength}, active={self._active})"
        )


def _normalize_layer_indices(
    layer_indices: Optional[Iterable[int]],
    num_layers: int,
) -> List[int]:
    if layer_indices is None:
        return []
    deduped: List[int] = []
    seen = set()
    for raw_idx in layer_indices:
        if raw_idx is None:
            continue
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
            raise TypeError(f"Layer index must be an int, got {raw_idx!r}")
        if raw_idx < 0 or raw_idx >= num_layers:
            raise IndexError(
                f"Layer index {raw_idx} out of bounds for model with {num_layers} layers "
                f"(valid range: 0..{num_layers - 1})."
            )
        if raw_idx not in seen:
            seen.add(raw_idx)
            deduped.append(raw_idx)
    return deduped


def apply_ffn_suppression(
    model: nn.Module,
    layer_indices: Optional[Iterable[int]],
    suppression_strength: float = DEFAULT_SUPPRESSION_STRENGTH,
) -> FFNSuppressionHandle:
    """Attach forward pre-hooks on `layer.mlp.down_proj` for selected decoder layers.

    For each layer index `l` in `layer_indices`, scales the intermediate gated FFN
    activation entering `down_proj` by `suppression_strength`:

        down_proj((act_fn(gate_proj(x)) * up_proj(x)) * suppression_strength)

    This is bit-for-bit equivalent to `LlamaMLP_w_act_inhibit` and
    `Qwen2MLP_w_act_inhibit` in the vendored `src/transformers` fork.

    Args:
        model: Stock Hugging Face causal LM (Llama, Qwen2, Gemma2, Mistral) or
            compatible PyTorch module.
        layer_indices: Zero-based decoder layer indices to suppress (e.g.
            `LLAMA3_8B_LAYERS = [19..26]`). `None` or empty is a no-op.
        suppression_strength: Scalar multiplier (`0.0` = full mute, `0.25` =
            default ParamMute suppression, `1.0` = no-op, `>1.0` = amplification).

    Returns:
        An `FFNSuppressionHandle`; call `.remove()` to restore the model.
    """
    strength = float(suppression_strength)
    if not math.isfinite(strength):
        raise ValueError(
            f"suppression_strength must be finite, got {suppression_strength!r}"
        )

    layers = _resolve_decoder_layers(model)
    normalized_indices = _normalize_layer_indices(layer_indices, len(layers))
    if not normalized_indices:
        return FFNSuppressionHandle([], [], strength)

    def _make_pre_hook(scale: float):
        def _pre_hook(_module: nn.Module, args: Tuple[Any, ...]):
            if not args:
                return args
            return (args[0] * scale, *args[1:])

        return _pre_hook

    pre_hook = _make_pre_hook(strength)
    handles: List[torch.utils.hooks.RemovableHandle] = []
    try:
        for idx in normalized_indices:
            down_proj = _resolve_down_proj(layers[idx], idx)
            handles.append(down_proj.register_forward_pre_hook(pre_hook))
    except Exception:
        for h in handles:
            h.remove()
        raise

    return FFNSuppressionHandle(handles, normalized_indices, strength)


@contextmanager
def ffn_suppression(
    model: nn.Module,
    layer_indices: Optional[Iterable[int]],
    suppression_strength: float = DEFAULT_SUPPRESSION_STRENGTH,
) -> Iterator[FFNSuppressionHandle]:
    """Context manager applying ParamMute FFN suppression and removing hooks on exit."""
    handle = apply_ffn_suppression(
        model=model,
        layer_indices=layer_indices,
        suppression_strength=suppression_strength,
    )
    try:
        yield handle
    finally:
        handle.remove()
