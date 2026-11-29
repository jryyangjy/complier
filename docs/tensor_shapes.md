# SmolVLA — Tensor Shapes

Symbols: B=batch(=1), `L_img`=image token len, `L_lang`≤48, `PL`=prefix_len
(= L_img·n_cam + L_lang + 1), `CS`=chunk_size=50, `M`=max_state/max_action=32,
`H`=VLM text hidden, `H_e`=expert hidden=0.75·H, `hd`=head_dim,
`H_kv`=VLM kv heads, `Hkv_e`=expert kv heads.
(**(ckpt)** dims — H, heads, head_dim, image token count — read from the checkpoint
`SmolVLM2-500M` config at runtime; not hard-coded here.)

## Prefix (computed once)
| Tensor | Shape | dtype |
|---|---|---|
| images | `[B, 3, 512, 512]` (per cam, stacked by cam) | bf16 (in [-1,1]) |
| SigLIP img emb | `[B, L_img, H]` → ×√H | bf16 |
| lang emb | `[B, L_lang, H]` → ×√H | bf16 |
| state_proj | `[B, 1, H]` (in `[B,32]`→H) | bf16 |
| prefix_embs | `[B, PL, H]` | bf16 |
| prefix_pad_masks | `[B, PL]` bool | — |
| prefix_att_2d_masks | `[B, PL, PL]` bool | — |
| **prefix K/V (cache)** | per layer `[B, H_kv, PL, hd]` (post-RoPE) | bf16 |

## Suffix / denoise (per step, 10 steps)
| Tensor | Shape | dtype |
|---|---|---|
| x_t (noisy actions) | `[B, 50, 32]` | fp32 |
| timestep | `[B]` fp32 (t = 1 − 0.1·step) | fp32 |
| action_in_proj | `[B, 50, H_e]` | bf16 |
| time emb (TPE) | `[B, 1, H_e]` → expand `[B,50,H_e]` | bf16 |
| cat(action,time) | `[B, 50, 2·H_e]` | bf16 |
| action_time_mlp_in | `[B, 50, H_e]` (SiLU) | bf16 |
| action_time_mlp_out | `[B, 50, H_e]` = suffix_embs | bf16 |
| full_att_2d_masks | `[B, 50, PL+50]` bool | — |
| position_ids (suffix) | `[B, 50]` = prefix_offset + cumsum − 1 | i64 |
| expert Q | `[B, 50, Hkv_e, hd]` (post-RoPE) | bf16 |
| cached prefix K/V (read) | `[B, H_kv, PL, hd]` → expert k_proj/v_proj → `[B, PL, Hkv_e, hd]` | bf16 |
| attention (upcast) | Q,K,V fp32; attn out `[B, 50, H_e]` | fp32→bf16 |
| suffix_out (last CS) | `[B, 50, H_e]` | fp32 |
| action_out_proj (v_t) | `[B, 50, 32]` | fp32 |

## Euler update (per step)
`dt = −1/10`; `v_t` from expert; `x_t ← x_t + dt·v_t`. After 10 steps → clean
actions `[B, 50, 32]`, unpad to real action dim.
