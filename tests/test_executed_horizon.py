"""Shape-preserving attention tests for causal action-horizon specialization."""
from types import SimpleNamespace

import torch

from ai_compiler.executed_horizon import install_shape_preserving_attention


def test_shape_preserving_attention_restores_full_query_and_key_shapes():
    observed = {}

    class Expert:
        def eager_attention_forward(
            self, attention_mask, batch_size, head_dim,
            query_states, key_states, value_states,
        ):
            observed["query_shape"] = tuple(query_states.shape)
            observed["key_shape"] = tuple(key_states.shape)
            observed["value_shape"] = tuple(value_states.shape)
            observed["mask_shape"] = tuple(attention_mask.shape)
            observed["mask"] = attention_mask.clone()
            observed["query"] = query_states.clone()
            observed["key"] = key_states.clone()
            observed["value"] = value_states.clone()
            return query_states

    expert = Expert()
    model = SimpleNamespace(vlm_with_expert=expert)
    original = expert.eager_attention_forward
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 5, 2, 4)
    value = torch.randn(1, 5, 2, 4)
    mask = torch.tensor([[[1, 1, 1, 0, 0],
                          [1, 1, 1, 1, 0]]], dtype=torch.bool)

    cleanup = install_shape_preserving_attention(model, full_chunk=5)
    try:
        output = expert.eager_attention_forward(
            mask, 1, 4, query, key, value
        )
        assert tuple(output.shape) == tuple(query.shape)
        assert observed["query_shape"] == (1, 5, 3, 4)
        assert observed["key_shape"] == (1, 8, 2, 4)
        assert observed["value_shape"] == (1, 8, 2, 4)
        assert observed["mask_shape"] == (1, 5, 8)
        assert torch.equal(observed["query"][:, :2], query)
        assert torch.equal(observed["key"][:, :5], key)
        assert torch.equal(observed["value"][:, :5], value)
        assert torch.equal(observed["mask"][:, :2, :5], mask)
        assert not bool(observed["mask"][:, :, 5:].any())
        assert not bool(observed["mask"][:, 2:, :].any())
    finally:
        cleanup()

    assert expert.eager_attention_forward.__func__ is original.__func__
