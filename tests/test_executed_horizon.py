"""Shape-preserving attention tests for causal action-horizon specialization."""
from types import SimpleNamespace

import torch

from ai_compiler.executed_horizon import install_shape_preserving_attention


class _Expert:
    def __init__(self):
        self.observed = {}

    def forward_attn_layer(
        self, attention_mask, batch_size, head_dim,
        query_states, key_states, value_states,
    ):
        return self.eager_attention_forward(
            attention_mask, batch_size, head_dim,
            query_states, key_states, value_states)

    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim,
        query_states, key_states, value_states,
    ):
        self.observed = {
            "query_shape": tuple(query_states.shape),
            "key_shape": tuple(key_states.shape),
            "value_shape": tuple(value_states.shape),
            "mask_shape": tuple(attention_mask.shape),
            "mask": attention_mask.clone(),
            "query": query_states.clone(),
            "key": key_states.clone(),
            "value": value_states.clone(),
        }
        return query_states


def test_shape_preserving_self_attention_restores_full_horizon_qkv_and_mask():
    expert = _Expert()
    model = SimpleNamespace(vlm_with_expert=expert)
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 2, 4)
    value = torch.randn(1, 2, 2, 4)
    mask = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.bool)

    cleanup = install_shape_preserving_attention(model, full_chunk=5)
    try:
        output = expert.eager_attention_forward(mask, 1, 4, query, key, value)
        assert tuple(output.shape) == tuple(query.shape)
        assert expert.observed["query_shape"] == (1, 5, 3, 4)
        assert expert.observed["key_shape"] == (1, 5, 2, 4)
        assert expert.observed["value_shape"] == (1, 5, 2, 4)
        assert expert.observed["mask_shape"] == (1, 5, 5)
        assert torch.equal(expert.observed["query"][:, :2], query)
        assert torch.equal(expert.observed["key"][:, :2], key)
        assert torch.equal(expert.observed["value"][:, :2], value)
        assert torch.equal(expert.observed["mask"][:, :2, :2], mask)
        assert not bool(expert.observed["mask"][:, 2:, :].any())
        assert not bool(expert.observed["mask"][:, :, 2:].any())
    finally:
        cleanup()


def test_shape_preserving_cached_self_attention_pads_suffix_after_prefix():
    expert = _Expert()
    model = SimpleNamespace(vlm_with_expert=expert)
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 7, 2, 4)
    value = torch.randn(1, 7, 2, 4)
    # Five cached prefix tokens followed by a two-token causal action suffix.
    mask = torch.tensor([[[1, 1, 1, 1, 1, 1, 0],
                          [1, 1, 1, 1, 1, 1, 1]]], dtype=torch.bool)

    cleanup = install_shape_preserving_attention(model, full_chunk=5)
    try:
        output = expert.forward_attn_layer(mask, 1, 4, query, key, value)
        assert tuple(output.shape) == tuple(query.shape)
        assert expert.observed["query_shape"] == (1, 5, 3, 4)
        assert expert.observed["key_shape"] == (1, 10, 2, 4)
        assert expert.observed["value_shape"] == (1, 10, 2, 4)
        assert expert.observed["mask_shape"] == (1, 5, 10)
        assert torch.equal(expert.observed["query"][:, :2], query)
        assert torch.equal(expert.observed["key"][:, :5], key[:, :5])
        assert torch.equal(expert.observed["key"][:, 5:7], key[:, 5:])
        assert torch.equal(expert.observed["value"][:, :5], value[:, :5])
        assert torch.equal(expert.observed["value"][:, 5:7], value[:, 5:])
        assert not bool(expert.observed["key"][:, 7:].any())
        assert not bool(expert.observed["value"][:, 7:].any())
        assert torch.equal(expert.observed["mask"][:, :2, :7], mask)
        assert not bool(expert.observed["mask"][:, :, 7:].any())
        assert not bool(expert.observed["mask"][:, 2:, :].any())
    finally:
        cleanup()


def test_shape_preserving_self_attention_is_fullgraph_traceable():
    if not hasattr(torch, "compile"):
        return
    expert = _Expert()
    model = SimpleNamespace(vlm_with_expert=expert)
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 7, 2, 4)
    value = torch.randn(1, 7, 2, 4)
    mask = torch.tensor([[[1, 1, 1, 1, 1, 1, 0],
                          [1, 1, 1, 1, 1, 1, 1]]], dtype=torch.bool)
    cleanup = install_shape_preserving_attention(model, full_chunk=5)
    try:
        compiled = torch.compile(
            expert.forward_attn_layer, backend="eager", fullgraph=True)
        output = compiled(mask, 1, 4, query, key, value)
        assert tuple(output.shape) == tuple(query.shape)
        assert expert.observed["query_shape"] == (1, 5, 3, 4)
        assert expert.observed["key_shape"] == (1, 10, 2, 4)
        assert expert.observed["mask_shape"] == (1, 5, 10)
    finally:
        cleanup()


def test_shape_preserving_cross_attention_pads_queries_but_not_cached_prefix_kv():
    expert = _Expert()
    model = SimpleNamespace(vlm_with_expert=expert)
    query = torch.randn(1, 2, 3, 4)
    # Cached VLM prefix is independent of action horizon and can be longer
    # than the action chunk. It must retain exactly its original length.
    key = torch.randn(1, 7, 2, 4)
    value = torch.randn(1, 7, 2, 4)
    mask = torch.ones((1, 2, 7), dtype=torch.bool)

    cleanup = install_shape_preserving_attention(model, full_chunk=5)
    try:
        output = expert.eager_attention_forward(mask, 1, 4, query, key, value)
        assert tuple(output.shape) == tuple(query.shape)
        assert expert.observed["query_shape"] == (1, 5, 3, 4)
        assert expert.observed["key_shape"] == (1, 7, 2, 4)
        assert expert.observed["value_shape"] == (1, 7, 2, 4)
        assert expert.observed["mask_shape"] == (1, 5, 7)
        assert torch.equal(expert.observed["query"][:, :2], query)
        assert torch.equal(expert.observed["key"], key)
        assert torch.equal(expert.observed["value"], value)
        assert torch.equal(expert.observed["mask"][:, :2, :], mask)
        assert not bool(expert.observed["mask"][:, 2:, :].any())
    finally:
        cleanup()
