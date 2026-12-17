"""Tests for exact cross-denoise VLM-prefix K/V reuse in SmolVLA."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from ai_compiler.vla_context_cache import install_cross_step_expert_kv_cache


def apply_rope(x, position_ids):
    return x


class _CacheLayer:
    def __init__(self, batch=2, heads=4, seq=7, dim=2):
        self.keys = torch.randn(batch, heads, seq, dim)
        self.values = torch.randn(batch, heads, seq, dim)


class _Cache:
    def __init__(self):
        self.layers = [_CacheLayer() for _ in range(4)]


class _ExpertLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.Identity()
        self.self_attn = SimpleNamespace(
            q_proj=nn.Linear(8, 8, bias=False),
            k_proj=nn.Linear(8, 8, bias=False),
            v_proj=nn.Linear(8, 8, bias=False),
            head_dim=2,
        )


class _ExpertStack:
    def __init__(self):
        self.layers = nn.ModuleList([_ExpertLayer() for _ in range(4)])


class _FakeVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_vlm_layers = 4
        self.num_expert_layers = 4
        self.self_attn_every_n_layers = 2
        self.attention_mode = "cross_attn"
        self.lm_expert = _ExpertStack()
        self._vlm_layers = [object() for _ in range(4)]
        self._cache = _Cache()

    def get_vlm_model(self):
        return SimpleNamespace(text_model=SimpleNamespace(layers=self._vlm_layers))

    def get_model_layers(self, models):
        return [self._vlm_layers, self.lm_expert.layers]

    def get_attention_interface(self):
        def attend(mask, batch_size, head_dim, query, key, value):
            return query + key.mean(dim=1, keepdim=True) + value.mean(dim=1, keepdim=True)
        return attend

    def forward(self, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None):
        return [None, None], self._cache

    def forward_cross_attn_layer(self, model_layers, inputs_embeds, layer_idx,
                                 position_ids, attention_mask, batch_size,
                                 head_dim, use_cache=True, past_key_values=None):
        expert_layer = model_layers[1][layer_idx]
        hidden = expert_layer.input_layernorm(inputs_embeds[1])
        shape = hidden.shape[:-1]
        hidden_shape = (*shape, -1, expert_layer.self_attn.head_dim)
        hidden = hidden.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
        query = expert_layer.self_attn.q_proj(hidden).view(hidden_shape)
        kv = past_key_values.layers[layer_idx]
        key = kv.keys.transpose(1, 2).to(
            dtype=expert_layer.self_attn.k_proj.weight.dtype).reshape(
                kv.keys.shape[0], kv.keys.shape[2], -1)
        value = kv.values.transpose(1, 2).to(
            dtype=expert_layer.self_attn.v_proj.weight.dtype).reshape(
                kv.values.shape[0], kv.values.shape[2], -1)
        key = expert_layer.self_attn.k_proj(key).view(
            *key.shape[:-1], -1, expert_layer.self_attn.head_dim)
        value = expert_layer.self_attn.v_proj(value).view(
            *value.shape[:-1], -1, expert_layer.self_attn.head_dim)
        expert_position_id = (
            position_ids - position_ids.min(dim=1, keepdim=True).values)
        query = apply_rope(query, expert_position_id)
        mask = attention_mask[
            :, -inputs_embeds[1].shape[1]:, :key.shape[1]]
        output = self.get_attention_interface()(
            mask, batch_size, head_dim, query, key, value)
        return [output], past_key_values


class _PolicyModel:
    def __init__(self):
        self.vlm_with_expert = _FakeVLM()


def test_cross_step_cache_projects_prefix_once_and_reuses_it():
    model = _PolicyModel()
    vlm = model.vlm_with_expert
    report = {}
    original_forward = vlm.forward
    original_cross = vlm.forward_cross_attn_layer

    prefix = torch.randn(2, 7, 8)
    suffix = torch.randn(2, 5, 8)
    position_ids = torch.arange(5).view(1, 5).expand(2, -1)
    mask = torch.ones(2, 5, 7)
    _, reference_cache = vlm.forward(
        attention_mask=torch.ones(2, 7, 7),
        position_ids=torch.arange(7).view(1, 7).expand(2, -1),
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    reference_outputs = {}
    model_layers = vlm.get_model_layers(
        [vlm.get_vlm_model().text_model, vlm.lm_expert])
    for layer_idx in (1, 3):
        reference_outputs[layer_idx] = vlm.forward_cross_attn_layer(
            model_layers, [None, suffix], layer_idx, position_ids,
            mask, 2, 2, use_cache=True,
            past_key_values=reference_cache)[0][0].clone()

    undo = install_cross_step_expert_kv_cache(model, report, solver_steps=10)
    counts = {}
    for layer_idx in (1, 3):
        layer = vlm.lm_expert.layers[layer_idx]
        counts[layer_idx] = {"k": 0, "v": 0}
        layer.self_attn.k_proj.register_forward_hook(
            lambda m, i, o, idx=layer_idx: counts[idx].__setitem__("k", counts[idx]["k"] + 1))
        layer.self_attn.v_proj.register_forward_hook(
            lambda m, i, o, idx=layer_idx: counts[idx].__setitem__("v", counts[idx]["v"] + 1))

    _, cache = vlm.forward(
        attention_mask=torch.ones(2, 7, 7),
        position_ids=torch.arange(7).view(1, 7).expand(2, -1),
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    assert report["cross_step_expert_kv_cache"]["cached_layers"] == [1, 3]
    assert report["cross_step_expert_kv_cache"]["runtime_populated"] is True
    assert report["cross_step_expert_kv_cache"]["prefix_tokens"] == 7
    assert report["cross_step_expert_kv_cache"]["cache_bytes"] > 0
    assert counts == {1: {"k": 1, "v": 1}, 3: {"k": 1, "v": 1}}

    for layer_idx in (1, 3):
        for _ in range(3):
            out, returned_cache = vlm.forward_cross_attn_layer(
                model_layers, [None, suffix], layer_idx, position_ids,
                mask, 2, 2, use_cache=True, past_key_values=cache)
            assert returned_cache is cache
            assert out[0].shape == (2, 5, 4, 2)
            assert torch.equal(out[0], reference_outputs[layer_idx])
        assert counts[layer_idx] == {"k": 1, "v": 1}

    assert report["cross_step_expert_kv_cache"]["projection_calls_avoided_per_action_chunk"] == 36
    undo()
    assert vlm.forward == original_forward
    assert vlm.forward_cross_attn_layer == original_cross


def test_cross_step_cache_is_ineligible_without_cross_attention():
    model = _PolicyModel()
    model.vlm_with_expert.attention_mode = "full"
    report = {}
    undo = install_cross_step_expert_kv_cache(model, report, solver_steps=10)
    assert report["cross_step_expert_kv_cache"]["enabled"] is False
    assert report["vla_passes"][-1]["legal"] is False
    undo()
