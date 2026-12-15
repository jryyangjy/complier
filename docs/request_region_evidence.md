# Request-lifetime specialization: completed exact ablations

## Architecture and mechanism

For each SmolVLA observation request, the perception producer computes fixed
prefix K/V. The action expert runs ten Euler evaluations of the changing action
state. Odd cross-attention layers project the same perception K/V to the expert's
representation at every evaluation, and attention then repeats layout and dtype
conversion. Even self-attention layers combine the fixed prefix with the current
action-dependent suffix.

FlowSpec specializes these distinct producer/consumer interfaces at request
scope. The exact path preserves the original projection kernels, matrix
multiplication shapes, softmax, output dtype and all ten Euler evaluations.

- Projection specialization binds 16 cross-layer K/V projections once per
  request rather than 160 times.
- Final-layout specialization also constructs the cross-attention consumer's
  head-expanded, appropriately typed K/V tensors once per request. Dynamic Q,
  attention scores, normalization and value reduction remain in each step.
- The captured action region binds fresh request context once. No reuse across
  observation requests. The raw-context size reported by this implementation is
  3,624,960 bytes; this is an interface-size statistic, not measured total DRAM
  traffic.
- The optional suffix arena (commit 1e5d46a) materializes the self-attention
  prefix once and writes the action suffix at each evaluation. It is a separate
  ablation and is not included in the completed results below.

This is architecture-specific specialization of known compiler principles,
not a claim to invent LICM or CUDA Graphs. The meaningful comparison switches
only the consumer transformation on/off under the identical whole-loop
exact graph. No altered weights, omitted action evaluations, or approximate
cross-request cache.

## Completed measurements (RTX 5090, TF32 disabled)

Each job allocates one GPU, runs four alternating AB/BA pairs with fresh
independent processes, and checks the same 25 real observations per arm per
round. This includes the saved input from the actual anomalous Spatial
seed45/task0 closed-loop gate. The benchmark freezes and hashes the input files.
All 25 outputs in each arm and round are bit-exact to eager; rollback checks
also have maximum error 0. Repeated observations are not independent tasks.

| Job | Round | Exact whole loop (ms) | Specialized (ms) | Relative reduction |
|---|---:|---:|---:|---:|
| 32346 projection | 0 | 34.983503 | 34.091425 | 2.550% |
| | 1 | 35.119823 | 34.049072 | 3.049% |
| | 2 | 35.017857 | 34.071440 | 2.703% |
| | 3 | 35.006464 | 34.054750 | 2.719% |
| 32347 projection + final layout | 0 | 35.522783 | 33.984465 | 4.331% |
| | 1 | 35.543825 | 34.019009 | 4.290% |
| | 2 | 35.550480 | 33.989855 | 4.390% |
| | 3 | 35.511456 | 33.980350 | 4.312% |

Median paired reduction: 2.7107% and 4.3210%, respectively. Both win 4/4
pairs. 144 projection calls eliminated per request; the layout arm also
eliminates 144 repeated K/V layout chains. These are program operation counts,
not hardware-counter measurements. The two jobs were separate GPU allocations;
do not subtract their absolute timings to claim an isolated layout-only win.

The original repeated-install process (32345) hit a CUDA illegal-address error
after successful initial blocks. Jobs 32346/32347 avoid that issue via process
isolation; repeated in-process installation is not established safe by them.

## Interpretation and reproduction

The exact request-region path is slower than the earlier approximate-numerics
Inductor-based full architecture path (17.75 ms on Spatial closed-loop
measurements). Its contribution is a separately measured optimization on a
bit-exact backend, including the actual outlier. Do not claim it replaces the
fast path or that the independent 4.32% is an additional gain on top of 17.75 ms.
Full closed-loop evaluation of this new exact region is distinct from the
previously completed 50-episode ten-step architecture-plan study.

- implementation: ai_compiler/request_action_region.py
- benchmark: benchmarks/vla_architecture_paired.py
- projection protocol: scripts/slurm/vla_request_region_isolated.sbatch
- final-layout protocol: scripts/slurm/vla_request_layout.sbatch
- fixed projection commit: bda932c2fbe73d82c77afd5653017da96f4f86c3
- fixed layout commit: 3805d352cdf6fd2c17ec9c3ec86547aaff899939
- artifacts under /cluster/data/users/yjy/FlowSpec/artifacts/libero_demo/
  request_isolated_20261215_bda932c/ and request_layout_20261215_3805d35/.
