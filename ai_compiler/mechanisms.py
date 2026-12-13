"""Phase VIII §3 (§10.92): the VERIFIED mechanism registry — the AI's
measured history of what works, what is blocked, and how mechanisms
interact. Every entry carries its evidence provenance (task / progress.md
section / job where known). The one-shot AI decision reasons over this
registry instead of guessing; a mechanism's recorded CONDITIONS (workload,
stack, dependencies) are part of its validity — never assume transfer
without them (the spec: 历史机制收益/失败/交互 as first-class context).

Honesty rules: only entries with a REAL measurement live here; in-flight
verifications are marked as such; blocked directions keep their failure
evidence (they are decision-relevant: they close candidate corners)."""
from __future__ import annotations


def mechanism_registry() -> list:
    """Verified mechanisms. verdict ∈ {win, blocked, toxic, contract}."""
    return [
        # ---------------- Runtime layer ----------------
        {"id": "mark_step_begin", "layer": "Runtime",
         "axis": "mark_step_begin", "verdict": "win",
         "measured": "-0.64ms median, 5/5 paired wins vs frozen baseline "
                     "(fs_msB), cross-job confirmed",
         "evidence": "Task 13 §10.20 (jobs 29345/29346)",
         "interactions": ["unlocks kv_clone=False (Task-4 config) — the "
                          "combined system fs_msB_nokv measured -0.73ms"],
         "conditions": None},
        {"id": "kv_clone_off", "layer": "Runtime",
         "axis": "kv_clone=False", "verdict": "win",
         "measured": "with mark_step_begin: -0.73ms median (fs_msB_nokv, "
                     "5/5); drops the ~4.71MB/request prefill KV boundary "
                     "clone",
         "evidence": "Task 13 §10.20 (fs_msB_nokv)",
         "interactions": ["REQUIRES mark_step_begin=True: Task 4 (no clone, "
                          "no msB) fails 15/15 hard cudagraph_trees "
                          "errors; validate() encodes the dependency"],
         "conditions": "prefill region CUDA-graph captured"},
        # ---------------- Numerical layer ----------------
        {"id": "fp32_tf32", "layer": "Numerical",
         "axis": "fp32_precision=high", "verdict": "win",
         "measured": "-0.35ms paired @ B=1 (TF32 tensor cores for fp32 "
                     "GEMMs; the eager-attention fp32 QK^T stragglers "
                     "partly convert)",
         "evidence": "Task 20 §10.28",
         "interactions": ["CHANGES the fp32 GEMM candidate space — pin "
                          "tables are captured under one precision; "
                          "table_compatibility() enforces the match"],
         "conditions": "numerics convention change (NOT bit-identical); "
                       "must pass the never-relaxed gate"},
        {"id": "attn_qk_bf16", "layer": "Numerical",
         "axis": "attention_qk_dtype=bf16", "verdict": "win",
         "measured": "wall median -0.54ms 5/5 @ B=1; kernel GPU -0.75ms; "
                     "fp32 sgemm launches 176->0 (expert-attention QK^T "
                     "bmm -> bf16 tensorop, eager chain preserved)",
         "evidence": "Task 24 §10.32 (job 29389)",
         "interactions": ["QK^T dtype swap must be installed BEFORE the "
                          "prefill compile + denoise capture (CUDA graph "
                          "freezes the kernel choice at capture time)"],
         "conditions": "numerics convention change (bf16 input rounding, "
                       "NOT bit-identical); gate PASS measured"},
        # ---------------- Region layer ----------------
        {"id": "vision_batch_cameras", "layer": "Region",
         "axis": "vision_batch_cameras=True", "verdict": "win",
         "measured": "largest single lever since Task 6 @ B=1: 3xM256 -> "
                     "1xM768 cuts the vision-MLP GEMM pair 35% (M=256 is "
                     "wave-quantized at ~96 blocks / 170 SMs)",
         "evidence": "Task 22 §10.30",
         "interactions": ["skipped (with a report reason) for prefill "
                          "scopes that compile/replace embed_prefix "
                          "themselves (e.g. embed_export)"],
         "conditions": "numerics change (batched GEMM tiling, NOT "
                       "bit-identical); gate margin measured 4%"},
        # ---------------- Kernel layer: autotune pinning ----------------
        {"id": "pin_exhaustive_hybrid_b1", "layer": "Kernel",
         "axis": "autotune_pin (policy exhaustive_hybrid, workload B=1)",
         "verdict": "win",
         "measured": "median -1.497ms vs reduce-overhead, 5/5 wins "
                     "(AUTHORITATIVE B=1 perf claim, board 806baa89); "
                     "bit-identical replays, zero runtime benchmarks, "
                     "gate verified; cross-board golden reproduction "
                     "(cf366ddb, 6/6 hybrid arms)",
         "evidence": "task25z26/27/28 (§10.53-79); t25z47 numerics FINAL "
                     "(§10.88) — note: t25z47 TIMING was contaminated by "
                     "an execution-mode anomaly (bimodal, board-specific; "
                     "probe 25z48 NO_REPRO, §10.90)",
         "interactions": ["REQUIRES denoise.mode in the max-autotune "
                          "family (validate coupling)",
                          "REQUIRES the full cache robustness protocol "
                          "(RobustSpec; three contamination mechanisms "
                          "closed below)"],
         "conditions": "EXHAUSTIVE search space at capture time; "
                       "meta.workload must match the serving batch"},
        {"id": "pin_exhaustive_hybrid_b2", "layer": "Kernel",
         "axis": "autotune_pin (policy exhaustive_hybrid, workload B=2)",
         "verdict": "win",
         "measured": "median -0.94ms vs reduce-overhead, 5/5 wins; golden "
                     "d83f056284da2262 reproduced 5/5 hybrid arms under "
                     "the full protocol",
         "evidence": "task25z46 (§10.86, job 29926)",
         "interactions": ["same robustness + mode coupling as B=1"],
         "conditions": "B=2 serving; table captured under EXHAUSTIVE"},
        {"id": "budget_reallocation_b1", "layer": "Kernel",
         "axis": "autotune_pin (policy budget_reallocation, workload B=1)",
         "verdict": "win",
         "measured": "median -0.089ms OVER the exhaustive_hybrid table, "
                     "12/13 paired wins, 2 replays bit-identical, gate "
                     "PASS (ref c6868ca4e929bd86) — the B=1 best measured "
                     "so far. t25z49 full-protocol rerun FINAL: numerics/"
                     "determinism VERIFIED cross-job, timing "
                     "TIMING_CONTAMINATED (bimodal anomaly, §10.95); "
                     "t25z50 (§10.96): the -0.089 did NOT reproduce in a "
                     "noisy window -> treat as single tight-session "
                     "upper bound, NOT a cross-session-robust claim",
         "evidence": "task25z31/33 (§10.74-77)",
         "interactions": ["mechanism: the numerics gate acts as a SHARED "
                          "per-slot error budget — reverting one KEEP "
                          "slot EXHAUSTIVE->DEFAULT frees headroom that "
                          "funds a previously gate-blocked M=50 flip"],
         "conditions": "adoptive unit is the VERIFIED FROZEN FULL table; "
                       "never a re-freeze (a re-freeze is a new draw); "
                       "additive per-slot error deltas do NOT predict "
                       "combo gates (measured 5x)"},
        # ---------------- Graph layer ----------------
        {"id": "adopted_graph_passes", "layer": "Graph",
         "axis": "graph_passes=[per_request_licm, fuse_shared_input_linears]",
         "verdict": "win",
         "measured": "adopted pair in every verified system. Evidence "
                     "level per pass (passes registry): "
                     "per_request_licm benefit_class='unknown' (Task 1.5 "
                     "measured: legal+lossless, no isolated E2E win); "
                     "fuse_shared_input_linears benefit_class='positive' "
                     "(a priori, Task 18 census: fewer tiny-GEMM launches)",
         "evidence": "passes registry (ai_compiler/passes) + Task 1.5/18",
         "interactions": ["fuse_shared_input_linears must run AFTER "
                          "per_request_licm (LICM removes the shared "
                          "input first)",
                          "changing the pass set CHANGES kernel shapes — "
                          "pin-table slot keys may not apply (provenance "
                          "check; regenerate via PinPipeline, never "
                          "assume additive)"],
         "conditions": None},
        # ---------------- Blocked / toxic / contract (decision corners) ----
        {"id": "m50_standalone_flips", "layer": "Kernel",
         "axis": "single-slot cuBLAS->triton M=50 flips",
         "verdict": "blocked",
         "measured": "0/6 standalone flips gate-safe (greedy, 25z27): "
                     "large flips break obsF, small flips break obsC "
                     "(thinnest margin +0.000055 over); tile-diverse "
                     "NON-argmin template probe (25z29) also recovered "
                     "no gate-safe standalone flip",
         "evidence": "task25z27/29 (§10.79-81)",
         "interactions": ["the SAME flips become gate-safe as FUNDED "
                          "combos under budget_reallocation (error-budget "
                          "funding) — the direction was NOT closed, it "
                          "was re-shaped"],
         "conditions": "per-slot gate margins are draw-contingent (FRZ "
                       "is a benchmark draw)"},
        {"id": "liho_no_e2e_win", "layer": "Graph",
         "axis": "graph_passes=[loop_invariant_hoisting]",
         "verdict": "blocked",
         "measured": "benefit_class='negative' — measured legal + lossless "
                     "but no E2E speedup on this model; the per_request "
                     "variant is the adopted licm axis",
         "evidence": "passes registry (loop_invariant_hoisting.py:23)",
         "interactions": [],
         "conditions": None},
        {"id": "h_m50_keep_all", "layer": "Kernel",
         "axis": "H_M50 hybrid config (keep ALL cuBLAS->triton flips)",
         "verdict": "blocked",
         "measured": "obsF=0.03261 FAIL — the 6 cuBLAS->triton flips "
                     "systematically break the obsF wall",
         "evidence": "task25z26 attribution (§10.72)",
         "interactions": ["H_triton7 = keep the 7 gate-safe triton->triton "
                          "flips, revert the 6 cuBLAS->triton — the "
                          "verified hybrid"],
         "conditions": None},
        {"id": "atlc_flag_toxic", "layer": "Contract",
         "axis": "TORCHINDUCTOR autotune_local_cache=False",
         "verdict": "toxic",
         "measured": "the 'leak kill' flag is ITSELF toxic: it changes the "
                     "inductor_meta codegen baked into generated template "
                     "modules -> PyCodeCache key -> TritonTemplateCaller."
                     "hash_key -> 113 GEMM partial-slot misses even with "
                     "a private fresh dir (25z43 factorial)",
         "evidence": "§10.83",
         "interactions": ["RobustSpec.atlc_default=False makes a pinned "
                          "plan invalid (validate + executor enforce)"],
         "conditions": "never flip; contamination defenses are the "
                       "private dir + .best_config neutralization"},
        {"id": "shared_cache_dir_leak", "layer": "Contract",
         "axis": "shared TORCHINDUCTOR_CACHE_DIR across pinned processes",
         "verdict": "toxic",
         "measured": "stale worker-side .best_config entries leak across "
                     "jobs (13 prefill pw kernels silently leak, "
                     "d83f->6733)",
         "evidence": "25z41/43 (§10.82-83)",
         "interactions": ["fix = fresh PRIVATE dir per pinned process, "
                          "set at process STARTUP (SubprocPool workers "
                          "inherit env at first pool creation — a later "
                          "change cannot reach them); execute_plan now "
                          "ENFORCES this at the unified entry for "
                          "plan-field pins (§10.88)"],
         "conditions": None},
        {"id": "unpinned_bc_self_contamination", "layer": "Contract",
         "axis": "unpinned arm writing .best_config in a shared process",
         "verdict": "toxic",
         "measured": "the base (unpinned) arm writes ITS OWN autotune "
                     "decisions (27 files B=2 / 24 files B=1); the next "
                     "pinned arm's compile workers read them at pw-module "
                     "decoration -> single-launcher CachingAutotuner -> "
                     "the parent atoc hook never fires for shared-module "
                     "kernels -> 9597-class drift (gate correctly FAILed)",
         "evidence": "25z44/45/46 (§10.84-86)",
         "interactions": ["fix = AutotunePin.install() neutralizes all "
                          "*.best_config from the active cache dir "
                          "(pinned arms empirically write zero)"],
         "conditions": None},
        {"id": "robustness_contract", "layer": "Contract",
         "axis": "RobustSpec (private_fresh_cache_dir + atlc_default + "
                 "bc_neutralized)",
         "verdict": "contract",
         "measured": "the three preconditions are NOT free performance "
                     "axes — validate() REQUIRES the full protocol for "
                     "any pinned plan; the executor enforces the "
                     "in-process halves and records the state",
         "evidence": "§10.86-88",
         "interactions": ["tables stamped with meta.robustness record the "
                          "protocol standing (pin_table_info surfaces it)"],
         "conditions": None},
        # ---------------- §5 measured decision facts (task26) -----------
        {"id": "cross_layer_full_stack_only", "layer": "Contract",
         "axis": "arm-scope completeness (graph/region/kernel/runtime/full)",
         "verdict": "contract",
         "measured": "11-method comparison (§5): the AI one-shot FULL "
                     "plan matches the best-measured oracle within "
                     "platform noise in BOTH workloads (+0.109ms B=1, "
                     "+0.097ms B=2; fewest kernel launches; bit-identical "
                     "B=2 numerics 0.0260 vs the manual stack; ZERO GPU "
                     "search budget vs random search's ~20-28 GPU-min). "
                     "NO single-layer arm reproduces the win: ai-region "
                     "-6.3ms but gate-FAIL (obsA 0.0310 > 0.03 — numerics "
                     "axes unreachable from region scope), ai-kernel "
                     "gate-FAIL + no speedup, ai-runtime ~neutral, "
                     "ai-graph -1.6ms",
         "evidence": "task26 §5 (§10.99, jobs 30500/30501, docs/"
                     "phase8_p8_methods_report.md)",
         "interactions": ["fp32_precision lives in ai-KERNEL scope while "
                          "pin tables live in ai-REGION scope: parse_plan "
                          "legally forbids pairing them across scopes — "
                          "the verified deliverable stack is only "
                          "expressible by a full-scope plan"],
         "conditions": "differences < ~1ms are execution-state noise "
                       "(§10.96); compare at >=1ms resolution"},
        {"id": "b2_error_budget_needs_stack", "layer": "Numerical",
         "axis": "error-budget feasibility at B=2 (M=100 denoise)",
         "verdict": "contract",
         "measured": "all three official torch.compile baselines FAIL "
                     "the B=2 never-relaxed gate in TWO independent jobs "
                     "(obsB 0.0424 / 0.0489 vs budget 0.03), with "
                     "bit-identical obsB across the three baselines per "
                     "job; B=2 baseline numerics also DRIFT across jobs "
                     "(0.0424 -> 0.0489) = Inductor autotune-selection "
                     "stochasticity. The pinned+mechanism stack passes "
                     "(0.0260) — at B=2 it is the condition for passing "
                     "correctness at all, not just a speed optimization",
         "evidence": "task26 §5 jobs 30435(first, baselines clean)/"
                     "30436 + 30500/30501 (§10.98-99)",
         "interactions": ["B=1 official baselines DO pass (obsB 0.0264) "
                          "— do not transfer this conclusion to B=1"],
         "conditions": "gate envelope task25m_b2_t25m.json; never "
                       "relaxed; baselines reported as measured"},
        {"id": "vision_slot_pin_capture", "layer": "Kernel",
         "axis": "vision GEMM slots captured into the pin table "
                 "(frozen-denoise-preserving augment of t25z33)",
         "verdict": "win",
         "measured": "task30 job 30857 (board 806baa89): capture1 over the "
                     "frozen t25z33 denoise table served 400/400 seeded hits "
                     "(denoise numerics frozen by construction) and recorded "
                     "5 new vision GEMM slots; the draw REPRODUCES task29's "
                     "mixed winners (triton on mm 3072x768@768x3072 0.0670 / "
                     "@768x768 0.0219 / addmm 0.0220; ATen on 3072x3072 and "
                     "192x12288). Replay x2 BIT-IDENTICAL on 6/6 obs, 546/546 "
                     "hits 0 misses, never-relaxed gate PASS (worst C 0.0333 "
                     "<= 0.0350). task31 §10.103 (job 30888, board 40c915e4) "
                     "confirmed IN-JOB PAIRED: median(mapin-cur) -1.237ms "
                     "5/5 (diffs -1.31..-1.19), 10/10 gate PASS, mapin AND "
                     "cur bit-identical across all 5 installs each, mapin "
                     "bits/obs identical to task30's replays (cross-job "
                     "golden across 2 boards) -> VISION_PIN_ROBUST_ADOPTED",
         "evidence": "task30 §10.102 (job 30857) + task31 §10.103 (job "
                     "30888) building on task29 §10.101 (job 30766); table "
                     "results/autotune_pin_vision_ma_t30b1.json. B=2 "
                     "replication §10.104-105 (jobs 30991+31146): gate "
                     "PASS on draw 3/3 (the tight B=2 0.03-threshold "
                     "budget rejected draws 1-2), paired-confirmed "
                     "-0.933ms median 5/5 ROBUST_ADOPTED (sub-1ms E2E, "
                     "embed -0.8ms tight), cross-job golden, "
                     "results/autotune_pin_vision_ma_t30b2.json",
         "interactions": ["REQUIRES vision=cg_consolidated_ma scope on top "
                          "of the table (max_autotune compile produces the "
                          "captured shapes); parent table must stay frozen "
                          "for denoise determinism",
                          "unpinned ma installs remain stochastic per install "
                          "(task29: 4/5 gate FAILs) - the table is what makes "
                          "the win reproducible"],
         "conditions": "workload B=1; same board class (captured + verified "
                       "on fast board 806baa89)"},
        {"id": "prefill_backbone_ma_pin", "layer": "Kernel",
         "axis": "prefill VLM backbone GEMMs: max-autotune compile + "
                 "pin-captured slots on the frozen vision table",
         "verdict": "win",
         "measured": "task32 §10.108 (job 31367): isolated probe "
                     "-0.350ms median 5/5, region prefill_vlmf "
                     "1.80->1.45ms (-17%), stochastic-gate pattern as "
                     "expected; triton backbone kernels ALSO lower obs "
                     "errors (B 0.0261 vs 0.0548). task33 §10.109 (job "
                     "31368): capture on t30b1 -> 6 new slots ALL triton "
                     "(4 mm 241-token prefix-flow + 2 bmm attention), "
                     "replays x2 bit-identical, gate PASS. task34b "
                     "§10.111 (job 31383): paired vs the VERIFIED current "
                     "deliverable -0.272ms median (threshold -0.2), "
                     "10/10 gate PASS, both arms bit-identical x5, 5th "
                     "golden reproduction -> ROBUST_ADOPTED. task34 "
                     "first run (§10.110) INVALIDATED: unverified-hybrid "
                     "cur arm exposed that build_table's merge also "
                     "overwrites POINTWISE entries (22 changed) - "
                     "frozen-preservation covers GEMM slots only",
         "evidence": "results/autotune_pin_prefill_ma_t33b1.json + "
                     "task31_vision_pin_pair_t34b1fix.json; jobs "
                     "31367/31368/31383 (board 806baa89)",
         "interactions": ["REQUIRES prefill.mode=max-autotune on top of "
                          "the pinned table (parent t30b1 chain); "
                          "unpinned installs stochastic (task32 4/5)",
                          "merged tables re-validated on themselves; "
                          "never inherit a parent table's numerics "
                          "claim (§10.110 lesson)"],
         "conditions": "workload B=1; fast board 806baa89"},
    ]


def gpu_constraints() -> dict:
    """Static GPU-stack facts the one-shot decision needs (measured on
    this stack — the probe/capstone logs record capability + versions)."""
    return {
        "gpu": "NVIDIA GeForce RTX 5090",
        "arch": "sm_120 (Blackwell); torch.cuda capability (12, 0)",
        "sms": 170,
        "wave_quantization_note": "GEMM wave occupancy is SM-count-bound: "
                                  "M=256 runs ~96 blocks < 170 SMs "
                                  "(wave-quantized); cross-camera batching "
                                  "to M=768 improves occupancy (Task 22 "
                                  "measured -35% on the vision-MLP GEMM "
                                  "pair)",
        "torch": "2.9.1+cu128", "triton": "3.5.1",
        "serving_note": "batch=1 inference, fixed benchmark inputs; the "
                        "denoise loop is iterative flow-matching "
                        "(DEFAULT_DENOISE_STEPS=10 steps), B=1 denoise "
                        "GEMMs run at M=50 (the table slot keys confirm)",
    }


def static_knowledge() -> dict:
    """The combined static context block for build_context()."""
    return {"mechanisms": mechanism_registry(),
            "gpu_constraints": gpu_constraints()}