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

## Follow-up completed experiment: suffix arena (job 32360)

All four AB/BA pairs completed, all 25 observations per arm bit-exact and rollback error zero. The arena removes 16,312,320 bytes of repeated prefix copies by construction (not measured DRAM traffic). Paired latency changes: -0.210%, -0.395%, +0.060%, -0.248% reduction. Median reduction -0.229%, 1/4 wins. **Do not enable by default.**

## Actual closed-loop outlier analysis

CPU analysis of the saved seed45/task0 snapshots (`benchmarks/inspect_gate_snapshot.py`, commit 96af5da) confirms identical observation tensors, noise and reference action tensors across all three arms. Native/full IR full-chunk max error is 1.842514/1.821922. Largest difference is action index 39, dimension 6; reference -0.951253, full compiled 0.870670. The deployed controller consumes only the first 10 of 50 predicted actions. On those 10, max error is 0.008596/0.007163. Exact raw capture is zero throughout. This is a single recorded anomaly, not a claim about every subsequent observation. The original full-chunk gate remains unchanged. The new `executed_horizon_check` in `benchmarks/libero_solver_rollout.py` reports the live consumer horizon independently, with a same-algorithm reference.

## Full DP-Cache mechanism-transfer results

Job 32323 completed all 60 episodes. Original SmolVLA with fixed periodic velocity hold (six expert evaluations, ten Euler updates): 97.045 ms, 18/20 successes. Same schedule + native region compilation: 17.800 ms, 19/20 successes, 19/20 same-schedule numerical gates. Same schedule + FlowSpec: 13.896 ms, 18/20 successes, 18/20 gates. All 20 task success states agree between eager cache and FlowSpec. This is a mechanism transfer of the published ICML 2026 idea, not the author's official implementation or benchmark reproduction. The two numerical failures are retained.

## Consolidated request-region path (job 32366)

All eight configurations completed on the same allocated GPU with independent processes, two compilation sample orders, and the same 25 real observations. Normal/anomalous-first compilation respectively:

| Arm | Normal-first P50 ms | Anomaly-first P50 ms | Maximum full-action error (both orders) |
|---|---:|---:|---:|
| Native regional compiler + vision body | 23.010 | 22.955 | 0.010657 |
| Previous FlowSpec architecture plan | 20.153 | 20.162 | 0.011558 |
| Step IR, no per-step graph | 33.793 | 33.830 | 0.011558 |
| Request-level compiled IR | 19.551 | 19.549 | 0.011558 |

The actual anomalous saved input has error 0.009393 under both IR orders in this offline harness. The earlier in-rollout full-chunk failure remains documented; the offline result does not establish its cause or resolve it in closed loop. Relative to previous FlowSpec, request-level IR reduces offline latency about 3%. Relative to native regional compilation with the same vision optimization, about 15%. The exact layout path remains the bit-exact reference alternative, not the fastest path. Suffix arena is not an exposed production plan option.

The unified CompilePlan exposes just two request_region modes (compiled and exact_layout), with off preserving historical configurations. Both use the same compiler entry point and rollback. Commit 65a1dc297eabbae3e86094c0a375cdd3821b63e5 passed architecture plan contract checks for all four frozen proposals. Jobs 32372–32375 compare previous FlowSpec and integrated compiled IR on all four LIBERO suites, with the exact layout alternative in Spatial. These are fresh closed-loop runs and are not included in the completed 32366 replay results. Retain the original full-chunk gate and report the executed horizon separately. The current study concerns SmolVLA; do not infer cross-model transfer or official published method reproduction.


## Final closed-loop evaluation (completed jobs 32372–32375, 120 episodes)

All cases use the same SmolVLA checkpoint, 10 Euler/expert evaluations,
matched FP32 matmul/cuDNN settings (TF32 disabled), and frozen plans.
The previous and integrated plans are paired by task and seed. Latency
is the median of episode P50 values; the reduction column is the median
of within-case latency reductions, not the ratio of the displayed medians.

| Suite | Paired cases | Previous FlowSpec (ms) | Request IR (ms) | Paired reduction | Success previous/new | First-observation full gate new |
|---|---:|---:|---:|---:|---:|---:|
| Spatial | 20 | 17.524 | 16.712 | 4.652% | 18/20, 18/20 | 19/20 |
| Object | 10 | 17.730 | 17.029 | 3.965% | 9/10, 9/10 | 10/10 |
| Goal | 10 | 17.344 | 16.621 | 4.153% | 9/10, 9/10 | 10/10 |
| Long | 10 | 18.082 | 17.240 | 4.657% | 9/10, 9/10 | 10/10 |

Success states agree for **50/50** paired cases, with 45/50 successes
for each plan. The first-observation executed horizon gate passes 50/50,
maximum error 0.0092213 in either arm. Full-chunk gate passes 49/50;
the same Spatial seed45/task0 outlier remains (1.8219224).
Do not conflate a diagnostic gate failure with task failure or discard it.

The separate exact-layout arm completes all 20 Spatial episodes, with
18/20 successes, 20/20 agreement with previous FlowSpec and 20/20 bit-exact
first-observation full chunks, median P50 27.996 ms. It is the high-fidelity
alternative, not a claim of bitwise equality at every subsequent chunk.

Final recommendation for this study: `fast_request_region` for latency,
`fast_request_exact` for the separately validated exact path. These are
opt-in plans, not a change to default execution. Preserve prior plans as
controls; no suffix arena. All code and protocols are pinned at
65a1dc297eabbae3e86094c0a375cdd3821b63e5. Machine-readable summaries generated
with benchmarks/summarize_matched_rollouts.py (02e0acf) are under
`artifacts/libero_demo/request_final_evidence_20261216_02e0acf/` on the cluster.
The same unified plans are being validated over all available recorded
observations in job 32379; the completed closed-loop results above do not
depend on that replay run.

This is cross-task-suite evidence for SmolVLA, not cross-VLA-architecture
validation. The single-Euler and DP-Cache transfer controls use the same
frozen weights; neither is an official published implementation reproduction.


## Complete recorded-observation validation (job 32379)

The final replay completed on the same 301 frozen inputs for each arm:
300 recorded chunks from the 50 suite/seed/task cases and the separate
actual first-observation diagnostic snapshot. Files and SHA-256 hashes
match across all arms. TF32 is disabled. Each arm is a fresh process.

| Arm | Median P50 ms | Full-chunk gate | Executed-horizon gate | Maximum full/horizon error |
|---|---:|---:|---:|---:|
| Previous FlowSpec | 20.192863 | 299/301 | 300/301 | 0.829106/0.829106 |
| Integrated request IR | 19.574017 | 299/301 | 300/301 | 0.829106/0.829106 |
| Exact consumer layout | 34.008368 | 301/301 | 301/301 | 0/0 |

The integrated region reduces median latency by 3.065%. Every individual
full-chunk and executed-horizon error is identical between the two compiled
arms (verified by `benchmarks/inspect_final_replay.py`, edae094), and all
rollback checks have zero error. The two shared failures occur in Spatial
task 8: seed44/chunk005 (full and executed-horizon 0.8291056), and
seed45/chunk003 (full 0.2271196, executed-horizon 0.0056942). Both are zero
on the exact-layout arm. The earlier first-observation gate results are
unchanged; the broader replay exposes one additional executed-horizon
failure. Do not claim universal numerical fidelity of the compiled path.

Pinned replay commit 2daf7497179a5ecd473786e3d65a8694d6b8d29a.
Artifacts: `request_final_replay_20261216_2daf749/`, including the
machine-readable outlier report. This experiment is numerical replay, not
301 new independent robot episodes. The closed-loop comparison remains 120
episodes. Job 32380 uses the same frozen sample list and the same final
request plan, changing only the installed Inductor option
`TORCHINDUCTOR_EMULATE_PRECISION_CASTS` from 0 to 1, in separate processes
on one allocated GPU. It is a focused numerical-backend diagnostic, not an
additional proposed architecture contribution.


## Precision-cast diagnostic (job 32380, completed)

Same 301 inputs, same integrated request IR plan and same allocated GPU,
separate fresh processes with the Inductor eager cast-emulation option
disabled/enabled. Median P50: 18.175536/18.103488 ms. Full-chunk max error:
0.829106/0.485526; executed-horizon max error: 0.829106/0.182455.
Full-chunk gates remain 299/301, executed-horizon gates remain 300/301.
Thus preserving cast boundaries reduces the worst observed executed-horizon
error by 78.0%, but does not satisfy the original 0.03 tolerance.
This diagnostic is not adopted as the final precision fix. Neither the
full-chunk nor executed-horizon threshold is changed.

The existing gate-replay diagnostic now accepts explicit recorded sample paths
and traces the same-state velocity errors per Euler evaluation and the worst
output dimension (4973570). The focused Task 8 experiment selects the two
known failing recordings and an adjacent control, under both cast settings.
The current high-performance plan and the separately validated exact path
remain frozen pending evidence of a complete numerical fix.


### Focused trajectory diagnosis (job 32381)

The original compiled IR trace reproduces both recorded failures. In the
first failing observation (Spatial seed44/task8/chunk005), the largest
error is at action index 0, dimension 6: eager -0.6120167, compiled
0.2170889. Noise mutation and eager repeat errors are zero. The actual
trajectory velocity max errors over ten evaluations are
0.030246, 0.027174, 0.021556, 0.026037, 0.044729, 0.189612,
0.119214, 0.135242, 0.766658, 7.378890. Evaluating each compiled step
on the corresponding eager state instead gives
0.030246, 0.029090, 0.022035, 0.024763, 0.038475, 0.049932,
0.280317, 0.055093, 0.242971, 0.063526. Thus the last step's large
difference is dominated by trajectory sensitivity to accumulated state
perturbation, rather than a 7.38 local error on identical inputs.
The other failure is action index 19/dim6 (0.227120); the adjacent
normal recording has max error 0.006065. This is a diagnosis, not a
proof of a universal error bound or identification of a single faulty
operator. Keep exact-layout as the validated strict-fidelity choice.
