import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from parammute.hooks import (
    DEFAULT_SUPPRESSION_STRENGTH,
    LLAMA3_8B_LAYERS,
    QWEN25_7B_LAYERS,
    apply_ffn_suppression,
    ffn_suppression,
    get_preset_layers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class StockSwiGLUMLP(nn.Module):
    """Exact math of stock Hugging Face `LlamaMLP` / `Qwen2MLP` / `MistralMLP`."""

    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class VendoredInhibitSwiGLUMLP(nn.Module):
    """Exact math of `LlamaMLP_w_act_inhibit` & `Qwen2MLP_w_act_inhibit` from `src/transformers`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        inhibit_strength: float,
        bias: bool = False,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = nn.SiLU()
        self.inhibit_strength = inhibit_strength

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            (self.act_fn(self.gate_proj(x)) * self.up_proj(x)) * self.inhibit_strength
        )


class TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, mlp: nn.Module):
        super().__init__()
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class TinyBaseModel(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class TinyCausalLM(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.model = TinyBaseModel(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class TinyPeftWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self._base = base

    def get_base_model(self) -> nn.Module:
        return self._base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._base(x)


def _build_paired_models(
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    inhibit_layers,
    inhibit_strength: float,
    bias: bool,
):
    torch.manual_seed(42)
    stock_layers = nn.ModuleList()
    vendored_layers = nn.ModuleList()
    inhibit_set = set(inhibit_layers)

    for idx in range(num_layers):
        stock_mlp = StockSwiGLUMLP(hidden_size, intermediate_size, bias=bias)
        if idx in inhibit_set:
            ref_mlp = VendoredInhibitSwiGLUMLP(
                hidden_size, intermediate_size, inhibit_strength=inhibit_strength, bias=bias
            )
        else:
            ref_mlp = StockSwiGLUMLP(hidden_size, intermediate_size, bias=bias)
        ref_mlp.load_state_dict(stock_mlp.state_dict())
        stock_layers.append(TinyDecoderLayer(hidden_size, intermediate_size, stock_mlp))
        vendored_layers.append(TinyDecoderLayer(hidden_size, intermediate_size, ref_mlp))

    return TinyCausalLM(stock_layers), TinyCausalLM(vendored_layers)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("strength", [0.0, 0.25, 0.5, 1.0, 1.5])
def test_hook_exact_numerical_equivalence_with_vendored_formula(bias: bool, strength: float):
    """Pre-hook on `down_proj` must match `LlamaMLP_w_act_inhibit` to <1e-6 (bit-exact)."""
    target_layers = [1, 3]
    stock_model, vendored_model = _build_paired_models(
        num_layers=4,
        hidden_size=16,
        intermediate_size=32,
        inhibit_layers=target_layers,
        inhibit_strength=strength,
        bias=bias,
    )
    torch.manual_seed(123)
    x = torch.randn(2, 5, 16)

    with torch.no_grad():
        baseline_out = stock_model(x)
        vendored_out = vendored_model(x)

        with ffn_suppression(stock_model, target_layers, strength) as handle:
            assert handle.active is True
            assert handle.layer_indices == [1, 3]
            hook_out = stock_model(x)

        # Clean removal on exit restores exact baseline output:
        assert handle.active is False
        restored_out = stock_model(x)

    max_diff = (hook_out - vendored_out).abs().max().item()
    assert max_diff < 1e-6
    assert max_diff == 0.0

    # Confirm suppression actually changes output when strength != 1.0:
    if strength != 1.0:
        assert (hook_out - baseline_out).abs().max().item() > 1e-4

    # Confirm post-exit output is bit-for-bit identical to baseline and zero hooks remain:
    assert (restored_out - baseline_out).abs().max().item() == 0.0
    for layer in stock_model.model.layers:
        assert len(layer.mlp.down_proj._forward_pre_hooks) == 0


def test_hook_cleanup_on_exception_and_manual_handle():
    stock_model, _ = _build_paired_models(
        num_layers=3,
        hidden_size=8,
        intermediate_size=16,
        inhibit_layers=[1],
        inhibit_strength=0.25,
        bias=False,
    )
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        baseline = stock_model(x)

    # Exception inside context manager must still detach hooks cleanly:
    with pytest.raises(RuntimeError, match="boom"):
        with ffn_suppression(stock_model, [0, 1], 0.25) as handle:
            assert handle.active is True
            raise RuntimeError("boom")
    assert handle.active is False
    for layer in stock_model.model.layers:
        assert len(layer.mlp.down_proj._forward_pre_hooks) == 0

    # Manual handle lifecycle + duplicate layer index deduplication (no double scaling):
    h = apply_ffn_suppression(stock_model, [1, 1], 0.25)
    assert h.layer_indices == [1]
    assert len(stock_model.model.layers[1].mlp.down_proj._forward_pre_hooks) == 1
    h.remove()
    assert h.active is False
    with torch.no_grad():
        assert torch.equal(stock_model(x), baseline)


def test_base_model_and_peft_wrapper_support_and_validation():
    stock_model, vendored_model = _build_paired_models(
        num_layers=3,
        hidden_size=8,
        intermediate_size=16,
        inhibit_layers=[2],
        inhibit_strength=0.25,
        bias=False,
    )
    x = torch.randn(1, 3, 8)
    peft_wrapped = TinyPeftWrapper(stock_model)

    with torch.no_grad():
        ref = vendored_model(x)
        with ffn_suppression(peft_wrapped, [2], 0.25):
            out_peft = peft_wrapped(x)
        with ffn_suppression(stock_model.model, [2], 0.25):
            out_base = stock_model.model(x)

    assert (out_peft - ref).abs().max().item() < 1e-6
    assert (out_base - ref).abs().max().item() < 1e-6

    # Empty / None layer list is a safe no-op:
    empty_h = apply_ffn_suppression(stock_model, [], 0.25)
    assert empty_h.active is False
    none_h = apply_ffn_suppression(stock_model, None, 0.25)
    assert none_h.active is False

    # Out-of-bounds index raises IndexError:
    with pytest.raises(IndexError):
        apply_ffn_suppression(stock_model, [3], 0.25)
    with pytest.raises(IndexError):
        apply_ffn_suppression(stock_model, [-1], 0.25)
    with pytest.raises(ValueError):
        apply_ffn_suppression(stock_model, [0], float("nan"))


def test_presets_and_zero_gpu_import():
    assert LLAMA3_8B_LAYERS == [19, 20, 21, 22, 23, 24, 25, 26]
    assert QWEN25_7B_LAYERS == [21, 22, 23, 24, 25, 26]
    assert DEFAULT_SUPPRESSION_STRENGTH == 0.25
    assert get_preset_layers("meta-llama/Meta-Llama-3-8B-Instruct") == LLAMA3_8B_LAYERS
    assert get_preset_layers("Qwen/Qwen2.5-7B-Instruct") == QWEN25_7B_LAYERS

    # Confirm `import parammute` succeeds with `torch` blocked (pure-stdlib core guarantee):
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import parammute; "
        "assert parammute.normalize_answer('The Cat!') == 'cat'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
