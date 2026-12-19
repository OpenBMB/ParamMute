# Vendored `src/transformers` Diff Summary

`src/transformers/` is kept intact in this repository for full backwards compatibility with the original paper training and evaluation commands (forked from `transformers==4.48.0.dev0`).

However, **only 9 files under `src/transformers/src/` carry ParamMute modifications**. For **inference and evaluation**, you do **not** need to install `src/transformers/` at all — use the zero-vendor runtime hook API in [`parammute/hooks.py`](../parammute/hooks.py) on any stock `transformers>=4.43` installation.

## Exact Mathematical Operation

In both `LlamaMLP_w_act_inhibit` and `Qwen2MLP_w_act_inhibit`, ParamMute applies a single scalar multiplier `inhibit_strength` to the gated intermediate FFN activation immediately before `down_proj`:

```python
# Stock LlamaMLP / Qwen2MLP:
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# ParamMute (*MLP_w_act_inhibit):
down_proj = self.down_proj((self.act_fn(self.gate_proj(x)) * self.up_proj(x)) * self.inhibit_strength)
```

For layers listed in `inhibit_layer_list`, this is bit-for-bit identical (`max |diff| == 0`) to registering a PyTorch `register_forward_pre_hook` on `layer.mlp.down_proj` that multiplies its input tensor by `suppression_strength` (implemented in `parammute.hooks.apply_ffn_suppression` and `parammute.hooks.ffn_suppression`).

## Inventory of the 9 Modified Files

| # | File under `src/transformers/src/` | Added / Modified Symbols | Purpose |
|---|---|---|---|
| 1 | `transformers/__init__.py` | Lazy import structure & `TYPE_CHECKING` exports for `Llama*`, `Qwen2*`, and `Gemma2*` custom classes | Expose custom classes from top-level `transformers` (note: lines 3237–3238 are missing a trailing comma between `"Qwen2ForCausalLM_w_act_inhibit"` and `"Qwen2ForInputContrastive_w_act_inhibit"`, so load Qwen2 classes via `AutoModelForCausalLM` or `transformers.models.qwen2` instead of top-level import) |
| 2 | `transformers/models/auto/modeling_auto.py` | `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` entries for `llama`, `qwen2`, `gemma2` | Allow `AutoModelForCausalLM.from_pretrained(..., config=config)` dispatch when `config.architectures` is set to a custom ParamMute class |
| 3 | `transformers/models/llama/__init__.py` | `_import_structure` & `TYPE_CHECKING` exports | Re-export LLaMA `*_w_act_inhibit`, `*InputContrastive*`, and legacy `*_pruning_*` classes |
| 4 | `transformers/models/llama/modeling_llama.py` | `LlamaMLP_w_act_inhibit`, `LlamaDecoderLayer_w_act_inhibit`, `LlamaModel_w_act_inhibit`, `LlamaForCausalLM_w_act_inhibit`, `LlamaForInputContrastivew_act_inhibit`, `InputContrastiveOutputWithPast`, `InputContrastive_logsigmoid_OutputWithPast`, plus legacy `Llama*_pruning_*` & `LlamaForInputContrastive` | Core LLaMA FFN activation suppression (`inhibit_strength`, `inhibit_layer_list`) and input-contrastive margin training (`initial_margin`, `final_margin`, `alpha`, `beta`) |
| 5 | `transformers/models/qwen2/__init__.py` | `_import_structure` & `TYPE_CHECKING` exports | Re-export Qwen2 `*_w_act_inhibit`, `*InputContrastive*`, and legacy `*_pruning_*` classes |
| 6 | `transformers/models/qwen2/modeling_qwen2.py` | `Qwen2MLP_w_act_inhibit`, `Qwen2DecoderLayer_w_act_inhibit`, `Qwen2Model_w_act_inhibit`, `Qwen2ForCausalLM_w_act_inhibit`, `Qwen2ForInputContrastive_w_act_inhibit`, `InputContrastiveOutputWithPast`, plus legacy `Qwen2*_pruning_*` | Core Qwen2 FFN activation suppression (`inhibit_strength`, `inhibit_layer_list`) and input-contrastive margin training (`initial_margin`, `final_margin`, `alpha`, `beta`) |
| 7 | `transformers/models/gemma2/__init__.py` | `TYPE_CHECKING` exports | Re-export experimental Gemma2 `*_pruning_*` & `Gemma2ForInputContrastive` classes |
| 8 | `transformers/models/gemma2/modeling_gemma2.py` | `InputContrastiveOutputWithPast`, `InputContrastive_logsigmoid_OutputWithPast`, `Gemma2Model_pruning_ffn`, `Gemma2_pruning_ffnForCausalLM`, `Gemma2ForInputContrastive` | Experimental Gemma2 FFN pruning and input-contrastive classes |
| 9 | `transformers/models/gemma2/modular_gemma2.py` | `__all__` entries for `Gemma2Model_pruning_ffn`, `Gemma2_pruning_ffnForCausalLM`, `Gemma2ForInputContrastive` | Export list alignment for modular Gemma2 |

## When You Still Need `src/transformers` vs. When You Do Not

| Workflow | Recommended Path | Needs `pip install -e src/transformers`? |
|---|---|---|
| CoFaithfulQA offline scoring (`parammute-eval`) | `pip install -e .` | **No** (0 GPU, pure stdlib) |
| ParamMute inference / evaluation (`Llama`, `Qwen2`, `Gemma2`, `Mistral`) | `parammute.hooks` + stock `transformers>=4.43` | **No** (bit-for-bit identical pre-hook) |
| UA-FFN activation visualization (`1_visualize.py`) | Stock `transformers>=4.43` | **No** |
| Standard SFT (`--train_mode sft`) with hooks or LoRA | Stock `transformers>=4.43` + `parammute.hooks` | **No** |
| Input-contrastive margin loss training (`--train_mode input_contrastive`) | `src/2_tuning/train.py` with `*ForInputContrastive*` classes | **Yes** (uses custom dual-pass contrastive loss in `modeling_llama.py` / `modeling_qwen2.py`) |
