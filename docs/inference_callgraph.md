# SmolVLA — Inference Call Graph

Paths relative to `third_party/lerobot/src/lerobot/policies/`. "Calls" = per
`predict_action_chunk` (B=1, 10 denoise steps). "Compilable" = capturable by
torch.compile / FX (see notes).

| Function | File:Line | In → Out | Calls | Stage | Compilable |
|---|---|---|---|---|---|
| `SmolVLAPolicy.predict_action_chunk` | `smolvla/modeling_smolvla.py:240` | batch dict → actions `[B,50,adim]` | 1× | entry | partial (queues/RNG break) |
| `VLAFlowMatching.sample_actions` | `:776` | imgs,lang,state,noise → actions | 1× | orchestration | yes (lambda closure) |
| `VLAFlowMatching.embed_prefix` | `:604` | imgs,lang,state → prefix embs/masks | 1× | prefix | yes |
| └ `embed_image` (SigLIP) | `smolvlm_with_expert.py:206` | img → img emb | 1×/cam | vision | yes |
| └ `state_proj` | `modeling_smolvla.py` (Linear) | `[B,32]` → `[B,vlm_hidden]` | 1× | prefix | yes |
| **prefix prefill** `vlm_with_expert.forward` | `smolvlm_with_expert.py:418` | `[prefix,None]` → `past_key_values` | **1×** | prefill | yes (fill_kv_cache branch) |
| └ `forward_attn_layer` | `:224` | prefix → +cache K/V | 16× (per layer) | prefill | yes |
| `euler_integrate` | `common/flow_matching.py:256` | noise → clean actions | **1× loop, 10 iters** | denoise | **loop body is the compile region** |
| `VLAFlowMatching.denoise_step` | `:827` | x_t, t → v_t | **10×** | denoise | yes (region) |
| └ `embed_suffix` | `:698` | x_t,t → suffix embs | 10× | denoise | yes (**TPE target**) |
| │  └ `action_in_proj` | Linear 32→H_e | `[B,50,32]`→`[B,50,H_e]` | 10× | denoise | yes |
| │  └ `create_sinusoidal_pos_embedding` | `common/vla_utils.py:41` | t→`[B,H_e]` | 10× | denoise | yes |
| │  └ `action_time_mlp_in` / SiLU / `action_time_mlp_out` | Linear 2H_e→H_e, H_e→H_e | `[B,50,2H_e]`→`[B,50,H_e]` | 10× | denoise | yes (**TPE target**) |
| └ `vlm_with_expert.forward` (denoise) | `:418` | `[None,suffix]`+cache → suffix out | 10× | denoise | yes |
| │  └ `forward_attn_layer` (self-attn, even idx) | `:224` | suffix → +cache append | 8×/step → **80×** | denoise | yes (in-place crop breaks) |
| │  └ `forward_cross_attn_layer` (odd idx) | `:298` | cached KV → expert out | 8×/step → **80×** | denoise | yes (**KV-proj hoist target**) |
| │  │  └ expert `k_proj`,`v_proj` on cached prefix KV | `:298` (body) | `[B,PL,vlm_kv]`→`[B,PL,exp_kv]` | 16×/step → **160×** | denoise | yes (**loop-invariant, hoist**) |
| │  └ `eager_attention_forward` | `:529` | Q,K,V → attn out | 16×/step → **160×** | denoise | yes (f32 upcast, custom softmax) |
| └ `action_out_proj` | Linear H_e→32 | `[B,50,H_e]`→`[B,50,32]` | 10× | denoise | yes |
| **KV crop** `layer.crop(...)` | `modeling_smolvla.py:858` | in-place shrink cache | 8×/step → **80×** | denoise | **NO — side effect, FX functionalization hazard** |

Notes:
- `H_e` = expert hidden = `text_config.hidden_size * 0.75`. `vlm_kv` = VLM
  `num_key_value_heads*head_dim`; `exp_kv` = expert `num_key_value_heads*head_dim`.
- `prefix prefill` runs **once**; the **10× denoise loop** is the hot region.
- Per step: 8 self-attn + 8 cross-attn = 16 attention layers; 16 cross-attn
  k/v projections (loop-invariant); 16 eager attentions.
- The only non-capturable op in the loop is the in-place `crop` (line 858);
  torch.compile functionalizes it (allocation churn) — a candidate for static-buffer planning.
