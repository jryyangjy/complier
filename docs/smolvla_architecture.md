# SmolVLA — Architecture (source-verified)

Source of truth: LeRobot @ commit `712d75a8ae62b1ddb9219992ad10c118241eb13a`
(`src/lerobot/policies/smolvla/`). Values marked **(ckpt)** come from the default
`SmolVLAConfig` and must be confirmed against `smolvla_base/config.json` at runtime
(Phase 5). Do not cite paper numbers instead.

## 1. Composition

SmolVLA = **frozen VLM backbone** + **action expert** (a narrower transformer copy),
coupled by cross-attention.

```mermaid
graph TD
  subgraph Prefix["Prefix (computed ONCE per chunk)"]
    IMG[RGB images<br/>resized 512x512, pad, norm -1..1]
    LANG[Language tokens<br/>max_len 48]
    ST[Robot state<br/>max_state_dim 32]
    VISION[SigLIP vision encoder<br/>frozen, bfloat16]
    IMGB[Image embeddings x dim^0.5]
    LANGB[Lang embeddings x sqrt(dim)]
    STP[state_proj: Linear(32 -> vlm_hidden)]
  end
  subgraph VLM["VLM text model (SmolVLM2-500M, first 16 layers, frozen)"]
    PREFILL[Prefix prefill<br/>self-attn over prefix<br/>fills DynamicCache prefix K/V]
  end
  subgraph Loop["Denoising loop: euler_integrate, num_steps = 10 (ckpt)"]
    SFX[embed_suffix<br/>action_in_proj + TPE + action_time MLP]
    SA[Self-Attn layers (idx 0,2,..14): 8 layers<br/>append suffix K/V, crop to prefix each step]
    CA[Cross-Attn layers (idx 1,3,..15): 8 layers<br/>expert k_proj/v_proj over CACHED prefix K/V]
    OUT[action_out_proj: expert_hidden -> 32]
    EUL[Euler update x_t <- x_t + dt*v_t, dt=-0.1]
  end
  ACT[Action chunk [B, 50, 32]]

  IMG --> VISION --> IMGB
  LANG --> LANGB
  ST --> STP
  IMGB --> PREFILL
  LANGB --> PREFILL
  STP --> PREFILL
  PREFILL -->|past_key_values (prefix KV)| SA
  PREFILL -->|past_key_values (prefix KV)| CA
  ACT0[noise x_1 [B,50,32]] --> SFX
  SFX --> SA
  SFX --> CA
  SA --> OUT
  CA --> OUT
  OUT --> EUL
  EUL -->|next step x_{t+1}| SFX
  EUL --> ACT
```

## 2. The two transformers

| | VLM text model | Action expert (`lm_expert`) |
|---|---|---|
| Backbone | SmolVLM2-500M text (Gemma-style) | Gemma-style LLM `AutoModel.from_config` |
| Layers | first `num_vlm_layers = 16` **(ckpt)** | `num_expert_layers = -1` → **= 16** (default) **(ckpt)** |
| hidden_size | `text_config.hidden_size` | `hidden_size * expert_width_multiplier(0.75)` |
| heads | `num_attention_heads`, `num_key_value_heads`, `head_dim` | narrower `num_key_value_heads*head_dim` |
| Trainable | **frozen** (`train_expert_only=True`) | trainable in training; **frozen here (inference)** |
| Role | embeds prefix, supplies cached prefix K/V | produces velocity field `v_t` over suffix |

**Interleaving** (`smolvlm_with_expert.py::forward`): for each of the 16 VLM layer indices,
`self_attn` if `layer_idx % self_attn_every_n_layers(2) == 0`, else `cross_attn`.
→ **8 self-attn layers + 8 cross-attn layers.**

## 3. Inference flow (one `predict_action_chunk`)

1. `embed_prefix` — SigLIP(img)·√d, lang·√d, `state_proj`; concat → prefix embs/masks.
2. **Prefix prefill** — `vlm_with_expert.forward([prefix, None], use_cache=True)` runs self-attn
   over the prefix and **fills `DynamicCache`** with post-RoPE prefix K/V. *Runs once.*
3. `euler_integrate(denoise_step, noise, 10)` — **10-step** flow matching (NOISE_AT_ONE, dt = −0.1):
   - `embed_suffix(x_t, t)`: `action_in_proj(x_t)` ⊕ TPE(t) → `action_time_mlp_in` → SiLU → `action_time_mlp_out`.
   - expert forward over suffix with the cached prefix K/V (8 self-attn + 8 cross-attn layers).
   - **KV crop**: each self-attn layer appended suffix K/V in place → `layer.crop(prefix_len - seq)` restores prefix.
   - `action_out_proj` → `v_t`; Euler update.
4. Output unpad to real action dim → `[B, 50, action_dim]`.

## 4. dtype & attention

- VLM + expert loaded `bfloat16`; **attention upcast to float32** in `eager_attention_forward`.
- Attention is a hand-written **eager** GQA implementation (`eager_attention_forward`):
  `QKᵀ/√d → mask → softmax → ·V`. This is the dominant compute in each layer.
- KV cache: `transformers.DynamicCache`, stored `[B, heads, seq, head_dim]`.

## 5. Key knobs (from `configuration_smolvla.py`)

`chunk_size=n_action_steps=50`, `max_state_dim=max_action_dim=32`, `resize_imgs_with_padding=(512,512)`,
`tokenizer_max_length=48`, `num_steps=10`, `use_cache=True`, `attention_mode="cross_attn"`,
`num_vlm_layers=16`, `self_attn_every_n_layers=2`, `expert_width_multiplier=0.75`,
`min_period=4e-3`, `max_period=4.0`, `compile_model=False`, `compile_mode="max-autotune"`.
VLM: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`.
