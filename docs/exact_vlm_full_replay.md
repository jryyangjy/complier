# Exact VLM full replay on RTX 5090

This is a research-only, same-input replay of the non-Inductor action path with exact prefix/camera graph capture. It does not alter SmolVLA weights, the 10-step Euler solver, action semantics, or the production branch.

The benchmark reuses the fixed 301 recorded chunks from the LIBERO Spatial/Object/Goal/Long suites and the adjacent diagnostic sample. Each arm runs in a fresh Python process with identical observations, initial noise, model checkpoint, and TF32-disabled reference math.

Arms:
- `native_control`: exact prefix/camera graph capture; original eager action-step arithmetic.
- `loop_exact`: capture the complete request loop without hoisting.
- `request_hoist`: hoist request-invariant K/V projections while retaining the original attention consumer layout.
- `request_layout`: exact custom attention consumer layout.
- `request_arena`: exact layout with suffix-buffer reuse.

Acceptance is reported separately from latency: all samples must be finite, the max-absolute error threshold is 0.03, and a deployable exact profile must additionally be bit-exact on all 301 samples with zero rollback error. No arm is promoted based on a small calibration subset alone.
