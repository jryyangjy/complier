# SmolVLA — Real Optimization Opportunities (Phase 3)

Ranked by (source evidence × expected value ÷ difficulty). All claims are tied to
specific source lines (LeRobot @ `712d75a8`). Runtime confirmation of FLOPs
shares comes after Phase 7 profiling.

---

## ★ 1. Cross-Attention KV-Projection Hoisting  (highest value)

- **Source Evidence**: `smolvlm_with_expert.py:298` `forward_cross_attn_layer`,
  denoise branch. Each denoise step, for every cross-attn layer:
  ```python
  key_states   = past_key_values.layers[layer_idx].keys.transpose(1,2)   # fixed prefix K
  value_states = past_key_values.layers[layer_idx].values.transpose(1,2) # fixed prefix V
  expert_key_states   = expert_layer.self_attn.k_proj(_key_states).view(...)   # <-- recomputed
  expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(...) # <-- recomputed
  ```
- **Current Implementation**: the cached prefix K/V are constant across all 10 denoise
  steps (they depend only on images/lang/state). Yet the expert's `k_proj`/`v_proj`
  are applied to them **every step**. With 8 cross-attn layers → **16 projections/step
  × 10 steps = 160 GEMMs**; only 16 are needed.
- **Optimization Opportunity**: compute the expert-projected prefix K/V **once** after
  prefill, store them, and read them in the loop (remove the two `Linear` calls from
  `denoise_step`).
- **Compiler Principle**: Loop-Invariant Code Motion (LICM) over the denoise loop;
  the projections are loop-invariant (read-only dependence on the prefix cache).
- **Expected Benefit**: removes 144 of 160 cross-attn KV projections (~10× on those
  GEMMs). Each is `[B, PL, vlm_kv]×[vlm_kv, exp_kv]`; `PL` (prefix len) is large
  (images dominate), so these are among the biggest per-step GEMMs. Modest but real
  % of total; confirm share in profiling.
- **Implementation Difficulty**: **Low**. Adapter-only: precompute once, replace two
  `Linear` calls with a buffer read. No semantic change (pure reordering of a
  read-only computation).
- **Validation Method**: (a) numeric — hoisted vs original `v_t` per step, max abs
  diff ≈ 0 (bf16: <1e-2 relative). (b) timing — denoise-step latency before/after.
  (c) confirm via FX graph that the projections leave the loop body.

---

## ★ 2. Temporal Partial Evaluation in `embed_suffix`  (confirmed pattern)

- **Source Evidence**: `modeling_smolvla.py:698` `embed_suffix`:
  ```python
  action_emb = self.action_in_proj(noisy_actions)                 # [B,50,H_e]
  time_emb   = create_sinusoidal_pos_embedding(t, H_e, 4e-3, 4.0) # [B,H_e]
  time_emb   = time_emb[:,None,:].expand_as(action_emb)           # broadcast to 50
  h          = torch.cat([action_emb, time_emb], dim=2)           # [B,50,2H_e]
  h          = self.action_time_mlp_in(h)                         # Linear(2H_e->H_e)
  h          = F.silu(h)
  h          = self.action_time_mlp_out(h)                        # Linear(H_e->H_e)
  ```
- **Current Implementation**: `action_time_mlp_in` is `Linear(2H_e→H_e)` applied to
  `cat(action, time)`. `time` is identical across all 50 action tokens **and** takes
  only 10 discrete values over the whole loop (t = 1−0.1·step).
- **Optimization Opportunity**: split the linear by the concat:
  `Linear(cat(a,t)) = W_a·a + (W_t·t + b)`. Since `t` is fixed per step,
  `c_t = W_t·t + b` (shape `[B,H_e]`) is a **per-timestep constant** → precompute
  once per step (or precompute all 10 ahead of time), then `h = W_a·a + c_t`.
- **Compiler Principle**: Partial evaluation / specialization on the constant
  timestep schedule; algebraic linear-split over a concat.
- **Expected Benefit**: halves the `2H_e→H_e` GEMM (the `W_t·a`-equivalent portion
  becomes a broadcast), removes the `[B,50,2H_e]` concat + its allocation, and can
  precompute all 10 `c_t` before the loop. Small absolute FLOPs (H_e moderate) but
  removes an allocation + concat in the hot loop.
- **Implementation Difficulty**: **Low–Med**. Requires care: split `W` of
  `action_time_mlp_in` into `W_a=weight[:H_e].T`, `W_t=weight[H_e:].T` (weight is
  `[H_e, 2H_e]`), keep `b`. fp16/bf16 rounding order changes → validate tolerance.
- **Validation Method**: numeric equivalence (split vs original `h`, track max rel
  diff); confirm removed concat/allocation via FX node count & allocator counters.

---

## 3. Mask / Position / Cache Specialization  (LICM + static buffers)

- **Source Evidence**: `denoise_step` (`:827`) recomputes each step:
  `prefix_pad_2d_masks = prefix_pad_masks[:,None,:].expand(...)` (step-invariant),
  `suffix_att_2d_masks = make_att_2d_masks(...)` (suffix masks constant; only
  position_ids move with prefix_offset), `prefix_offsets = prefix_pad_masks.sum(-1)`,
  `position_ids = prefix_offsets + cumsum(suffix_pad_masks) - 1` (constant!). Also
  `modeling_smolvla.py:858` **in-place** `layer.crop(...)` on the KV cache each step.
- **Current Implementation**: masks/positions are loop-invariant scalers of fixed
  prefix/suffix masks; the cache is mutated in place and restored every step.
- **Optimization Opportunity**: (a) hoist `full_att_2d_masks`, `position_ids`,
  `prefix_pad_2d_masks` out of the loop (computed once). (b) Replace the
  in-place append-then-crop with **pre-allocated static K/V buffers** indexed by
  step, eliminating the mutation.
- **Compiler Principle**: LICM; IR functionalization / static buffer planning
  (turn in-place cache ops into pure read/write of fixed buffers).
- **Expected Benefit**: removes per-step mask builds (small) and, more importantly,
  the cache append/crop allocation churn — reduces allocator pressure and lets
  torch.compile avoid functionalizing a mutation. Enables a clean full-loop compile.
- **Implementation Difficulty**: **Med**. Mask hoist is trivial; static-buffer
  planning is the real work (must preserve exact K/V semantics of self-attn layers).
- **Validation Method**: numeric (attn outputs identical); FX graph shows masks as
  loop-external; allocator stats / `torch.cuda.memory` for reduced churn.

---

## 4. Compilation Granularity study  (research, not a single pass)

- **Source Evidence**: `sample_actions` calls `euler_integrate(denoise_step, noise, 10)`
  — a fixed 10-iteration loop. `config.compile_model` (default False) compiles the
  whole `sample_actions`; `mode="max-autotune"`.
- **Current Implementation**: either eager (default) or whole-`sample_actions`
  compile. No study of intermediate granularity.
- **Optimization Opportunity**: compare (1) compile one `denoise_step` and loop the
  compiled call; (2) partially unroll 2/5/10 steps into a single region; (3) full
  10-step unroll. All execute identical math; differ in graph size, compile time,
  graph breaks, and runtime scheduling.
- **Compiler Procedure**: region formation / loop unrolling vs call-caching;
  measure the trade-off the course asks us to characterize (full-loop ≠ always faster).
- **Expected Benefit**: informative for the paper; may show a middle granularity
  dominates (small graph, cached binary, low recompile).
- **Implementation Difficulty**: **Low** (benchmark harness + a few `torch.compile`
  variants). No numeric risk (same math).
- **Validation Method**: for each granularity: FX node count, #compile regions,
  cold-start compile time, #graph breaks / recompiles, steady-state latency
  (P50/P95). Report in `docs/baseline_report.md`.

---

## Prioritized next actions
1. **Hoist cross-attn KV projections** (★1) — biggest, lowest-risk, cleanest
   "compiler principle → measurable win" story.
2. **Temporal partial eval** (★2) — confirmed pattern, second story.
3. Fold **mask/position hoist** (★3a) into the same pass as (1) if cheap.
4. Run **granularity study** (★4) as the measurement backbone.
> Profiling (Phase 7) may reorder this by actual FLOPs share; re-rank after
> `docs/baseline_report.md` is filled.
