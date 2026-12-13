#!/bin/bash
#SBATCH --job-name=fs_task2
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:rtx_5090:1
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/data/users/yjy/FlowSpec/logs/task2_%j.out
set -e
source /cluster/home/yjy/FlowSpec/scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source /cluster/data/users/yjy/FlowSpec/environments/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/data/users/yjy/FlowSpec/environments/flowspec
cd /cluster/home/yjy/FlowSpec
echo "code version: $(git rev-parse HEAD)"
# Phase VI Task 2 acceptance. TASK2_PHASE: context|accept
PHASE=${TASK2_PHASE:-context}
SEEDS=${TASK2_SEEDS:-8}
TAG=${TASK2_TAG:-$PHASE}
case "$PHASE" in
    task6probe)
        python benchmarks/task6_probe.py ;;
    task9)
        # Phase VI Task 9: unified frozen-system benchmark + ablation ladder.
        python benchmarks/task9_unified.py \
            --rounds "${TASK9_ROUNDS:-5}" --iters "${TASK9_ITERS:-30}" \
            --warmup "${TASK9_WARMUP:-5}" --tag "${TASK9_TAG:-t9uni}" ;;
    task10)
        # Phase VI Task 10: whole-vision-region capture retry (paired).
        python benchmarks/task10_wholecap.py \
            --rounds "${TASK10_ROUNDS:-5}" --iters "${TASK10_ITERS:-30}" \
            --warmup "${TASK10_WARMUP:-5}" --tag "${TASK10_TAG:-t10cap}" ;;
    task11)
        # Phase VI Task 11: denoise-side residual overhead profiling.
        python benchmarks/task11_overhead.py \
            --predicts "${TASK11_PREDICTS:-5}" --iters "${TASK11_ITERS:-30}" \
            --warmup "${TASK11_WARMUP:-5}" --tag "${TASK11_TAG:-t11ovh}" ;;
    task12)
        # Phase VI Task 12: prefill-phase compile strategies (paired).
        python benchmarks/task12_prefill.py \
            --rounds "${TASK12_ROUNDS:-5}" --iters "${TASK12_ITERS:-30}" \
            --warmup "${TASK12_WARMUP:-5}" --tag "${TASK12_TAG:-t12pre}" ;;
    task13)
        # Phase VI Task 13: cudagraph_mark_step_begin lever (paired).
        python benchmarks/task13_msb.py \
            --rounds "${TASK13_ROUNDS:-5}" --iters "${TASK13_ITERS:-30}" \
            --warmup "${TASK13_WARMUP:-5}" --tag "${TASK13_TAG:-t13msb}" ;;
    task14)
        # Phase VI Task 14: re-profile the new best system (fs_msB_nokv).
        python benchmarks/task14_reprof.py \
            --predicts "${TASK14_PREDICTS:-5}" --iters "${TASK14_ITERS:-30}" \
            --warmup "${TASK14_WARMUP:-5}" --tag "${TASK14_TAG:-t14rep}" ;;
    task8)
        # Task 8 leak-free compilation search (benchmarks/p3_search.py).
        # TASK8_SUBPHASE: suite|oracle|search|ai_eval|report (default suite).
        python benchmarks/p3_search.py --phase "${TASK8_SUBPHASE:-suite}" \
            --workload "${TASK8_WORKLOAD:-2/10}" \
            --budget "${TASK8_BUDGET:-16}" \
            --round "${TASK8_ROUND:-0}" \
            --total-budget "${TASK8_TOTAL_BUDGET:-16}" \
            --reps "${TASK8_REPS:-3}" --iters "${TASK8_ITERS:-30}" ;;
    task15)
        # Phase VI Task 15: extended-space leak-free AI search
        # (benchmarks/task15_search.py; execution-model axes msb/kv/vision).
        # TASK15_SUBPHASE: oracle|search|ai_prompt|ai_eval|report.
        python benchmarks/task15_search.py --phase "${TASK15_SUBPHASE:-oracle}" \
            --workload "${TASK15_WORKLOAD:-1/10}" \
            --strategy "${TASK15_STRATEGY:-random}" \
            --budget "${TASK15_BUDGET:-16}" \
            --round "${TASK15_ROUND:-oneshot}" \
            --total-budget "${TASK15_TOTAL_BUDGET:-16}" \
            --reps "${TASK15_REPS:-2}" --iters "${TASK15_ITERS:-30}" ;;
    task16)
        # Phase VI Task 16: B=2 scaling verification of fs_msB_nokv with
        # PLAN-LEVEL mark_step_begin (paired protocol, task16_b2.py).
        python benchmarks/task16_b2.py \
            --rounds "${TASK16_ROUNDS:-5}" --iters "${TASK16_ITERS:-30}" \
            --warmup "${TASK16_WARMUP:-5}" --batch "${TASK16_BATCH:-2}" \
            --tag "${TASK16_TAG:-t16b2}" ;;
    task18)
        # Phase VI Task 18a: GEMM shape attribution on the best system
        # (scoping profile for a horizontal-linear-fusion pass).
        # TASK18_SUBPHASE: gemms|fuse (default gemms).
        if [ "${TASK18_SUBPHASE:-gemms}" = "fuse" ]; then
            python benchmarks/task18_fuse.py \
                --rounds "${TASK18_ROUNDS:-5}" --iters "${TASK18_ITERS:-30}" \
                --warmup "${TASK18_WARMUP:-5}" --batch "${TASK18_BATCH:-1}" \
                --tag "${TASK18_TAG:-t18fuse}"
        elif [ "${TASK18_SUBPHASE}" = "dump" ]; then
            python benchmarks/task18_dump.py
        elif [ "${TASK18_SUBPHASE}" = "diag" ]; then
            python benchmarks/task18_diag.py
        else
            python benchmarks/task18_gemms.py \
                --predicts "${TASK18_PREDICTS:-5}" --warmup "${TASK18_WARMUP:-5}" \
                --batch "${TASK18_BATCH:-1}" --tag "${TASK18_TAG:-t18gemm}"
        fi ;;
    task19)
        # Phase VI Task 19: vision-body fusion via the export route (paired;
        # B-C = fuse pass effect, C-A = dynamo->export route cost).
        # TASK19_SUBPHASE: probe|bench.
        python benchmarks/task19_visionfuse.py \
            --subphase "${TASK19_SUBPHASE:-probe}" \
            --rounds "${TASK19_ROUNDS:-5}" --iters "${TASK19_ITERS:-30}" \
            --warmup "${TASK19_WARMUP:-5}" --batch "${TASK19_BATCH:-1}" \
            --tag "${TASK19_TAG:-t19vis}" ;;
    task20)
        # Phase VI Task 20: TF32 probe for the fp32-attention stragglers
        # (§10.27: eager_attention_forward QK^T in fp32, ~2.5ms @ B=2).
        python benchmarks/task20_tf32.py \
            --rounds "${TASK20_ROUNDS:-5}" --iters "${TASK20_ITERS:-30}" \
            --warmup "${TASK20_WARMUP:-5}" --batch "${TASK20_BATCH:-1}" \
            --tag "${TASK20_TAG:-t20tf32}" ;;
    task21)
        # Phase VI Task 21: eager-attention -> bf16 SDPA ceiling probe
        # (module-level swap on top of the Task-20 best system).
        python benchmarks/task21_sdpa.py \
            --rounds "${TASK21_ROUNDS:-5}" --iters "${TASK21_ITERS:-30}" \
            --warmup "${TASK21_WARMUP:-5}" --batch "${TASK21_BATCH:-1}" \
            --tag "${TASK21_TAG:-t21sdpa}" ;;
    task22)
        # Phase VI Task 22: cross-camera vision batching — GEMM M-scaling
        # probe (probe-before-build; wrapper only if >=15% direct reduction).
        python benchmarks/task22_visionbatch.py \
            --iters "${TASK22_ITERS:-200}" --tag "${TASK22_TAG:-t22scale}" ;;
    task22e2e)
        # Phase VI Task 22b: cross-camera vision batching — E2E paired
        # benchmark (batch arm adds vision_batch_cameras=True to the best
        # system; 4 arms paired rotated; probe job 29383 gave the GO:
        # B=1 MLP 12.1%/gelu 14.1%, B=2 MLP 43.5%, conv 37.8%).
        # NOTE: this case reads TASK22_* envs (NOT TASK2_*).
        python benchmarks/task22_visionbatch_e2e.py \
            --rounds "${TASK22_ROUNDS:-5}" --iters "${TASK22_ITERS:-30}" \
            --warmup "${TASK22_WARMUP:-5}" --batch "${TASK22_BATCH:-1}" \
            --tag "${TASK22_TAG:-t22e2e}" ;;
    task23)
        # Phase VI Task 23: post-Task-22 census re-ranking on the NEW best
        # system (steady-state, warmup-before-profile; phase attribution via
        # CompiledFxGraph device windows; top-K kernel ranking).
        python benchmarks/task23_recensus.py \
            --predicts "${TASK23_PREDICTS:-3}" --warmup "${TASK23_WARMUP:-8}" \
            --iters "${TASK23_ITERS:-30}" --batch "${TASK23_BATCH:-1}" \
            --tag "${TASK23_TAG:-t23rec}" ;;
    task24)
        # Phase VI Task 24: bf16 QK^T for attention (eager chain preserved;
        # Task-23 phase attribution found 160/176 fp32 sgemm in the denoise
        # graph = expert attention QK^T; Task-21 proved bf16 scores gate-safe
        # but lost on fmha overhead — this tests the dtype swap alone).
        python benchmarks/task24_bf16qk.py \
            --rounds "${TASK24_ROUNDS:-5}" --iters "${TASK24_ITERS:-30}" \
            --warmup "${TASK24_WARMUP:-5}" --batch "${TASK24_BATCH:-1}" \
            --tag "${TASK24_TAG:-t24qk}" ;;
    task24axis)
        # Phase VI Task 24 axis promotion: plan-level E2E smoke check
        # (attention_qk_dtype axis through execute_plan — report flags,
        # correctness gate, rollback restoration, paired smoke timing).
        # NOTE: reads TASK24AXIS_* envs.
        python benchmarks/task24_axis_e2e.py \
            --rounds "${TASK24AXIS_ROUNDS:-3}" --iters "${TASK24AXIS_ITERS:-20}" \
            --warmup "${TASK24AXIS_WARMUP:-5}" --batch "${TASK24AXIS_BATCH:-1}" \
            --tag "${TASK24AXIS_TAG:-t24axis}" ;;
    task25)
        # Phase VI Task 25: static per-GEMM census of the denoise graph
        # (best-system IR path; shape-propagated post-LICM census + fuse
        # simulation; read-only diagnostic for the denoise-GEMM lever).
        python benchmarks/task25_denoise_census.py \
            --batch "${TASK25_BATCH:-1}" --tag "${TASK25_TAG:-t25cen}" ;;
    task25b)
        # Phase VI Task 25b: denoise max-autotune probe (census-driven;
        # plan axis denoise.mode=reduce-overhead vs max-autotune on the
        # full best system; paired rotated rounds + mechanism census).
        python benchmarks/task25b_maxautotune.py \
            --rounds "${TASK25B_ROUNDS:-5}" --iters "${TASK25B_ITERS:-30}" \
            --warmup "${TASK25B_WARMUP:-5}" --batch "${TASK25B_BATCH:-1}" \
            --tag "${TASK25B_TAG:-t25bma}" ;;
    task25c)
        # Phase VI Task 25c: deterministic autotune pinning probe
        # (Task 25b follow-up option 1). FX graph cache FORCED OFF so every
        # install re-autotunes (otherwise cache hits would fake
        # determinism). Phases: A characterize selection drift -> B golden
        # capture (gate-passing install exports the pin table) -> C pin
        # validation (bit-identity across in-process + cross-process
        # installs, zero misses) -> D paired perf + census -> F B=2
        # workload. Pre-registered rule in the harness docstring.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25c_pin_probe.py \
            --rounds "${TASK25C_ROUNDS:-4}" --iters "${TASK25C_ITERS:-30}" \
            --warmup "${TASK25C_WARMUP:-5}" --batch "${TASK25C_BATCH:-1}" \
            --tag "${TASK25C_TAG:-t25c}" $TASK25C_EXTRA ;;
    task25f)
        # Phase VI Task 25f: output forensics for the MA cross-install jitter
        # (25e killed cuBLAS/cudagraph/fusion/code-drift hypotheses; alive:
        # template-kernel uninitialized reads vs cubin specialization).
        # z1 full-output diff forensics, z2 per-step trajectory spy,
        # z3 allocator-garbage sensitivity.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25f_forensics_probe.py \
            --phases "${TASK25F_PHASES:-z1,z2,z3}" \
            --table "${TASK25F_TABLE:-results/autotune_pin_denoise_t25c.json}" \
            --tag "${TASK25F_TAG:-t25f}" $TASK25F_EXTRA ;;
    task25h)
        # Phase VI Task 25h: compute-sanitizer initcheck on the MA+pin
        # denoise system (25f: dense TF32-scale diffs from step 0, output
        # garbage-sensitive => suspect a kernel reading never-written or
        # stale-pool memory). Two arms: (1) plain baseline hash in the same
        # no-cudagraph config, (2) initcheck under
        # PYTORCH_NO_CUDA_MEMORY_CACHING=1 so every allocation is a fresh
        # cudaMalloc (the caching allocator marks recycled blocks
        # "initialized" and would hide stale-data reads). Sanitizer report
        # -> kernel names + addresses. Arm failures are non-fatal.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        ART="${FLOWSPEC_ARTIFACTS:-/cluster/data/users/yjy/FlowSpec/artifacts}/task25h"
        mkdir -p "$ART"
        echo "=== arm 1: plain baseline ==="
        FLOWSPEC_COPY_SPY=1 \
        python benchmarks/task25h_initcheck_run.py --tag plain \
            || echo "plain arm FAILED rc=$?"
        echo "=== arm 2: compute-sanitizer initcheck ==="
        # system toolkit sanitizer (2023.1.0/CUDA 12.0-gen) does NOT support
        # sm_120 ("Device not supported", job 29517); CUDA 12.9.79 standalone
        # (2025.2.1.0) verified working on this GPU (initcheck smoke, 0 err).
        SAN=/cluster/data/users/yjy/FlowSpec/tools/cs129/usr/local/cuda-12.9/bin/compute-sanitizer
        SANLOG="$ART/initcheck_$(date +%s).log"
        # print-limit: job 29527 hit the 100-print default cap (4000 total,
        # first 100 all cudaMemcpy-source at denoise step 0); need the full
        # picture to separate memcpy noise from __global__ kernel reads.
        FLOWSPEC_COPY_SPY=1 \
        PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
        "$SAN" --tool initcheck --print-limit 20000 \
            --error-exitcode 0 --log-file "$SANLOG" \
            python benchmarks/task25h_initcheck_run.py --tag san \
            || echo "sanitizer arm rc=$?"
        echo "=== artifacts in $ART ==="
        ls -la "$ART"
        echo "=== initcheck log summary (last 40 lines) ==="
        tail -40 "$SANLOG" 2>/dev/null || echo "no sanitizer log"
        ;;
    task25i)
        # Phase VI Task 25i: deterministic pointwise/reduction pinning
        # (y6 verdict: ~270 pointwise/reduction config benchmarks re-run
        # per install, 50 winners drift => selection drift is the jitter;
        # initcheck 29531: production kernels clean). Capture one
        # gate-passing install of the FULL best system (two-phase: p1
        # GEMM pinned to the t25c golden family + pointwise native,
        # p2 fully native; <=6 attempts each — gate-passing draws are
        # the minority, obs-C is the binding constraint), then 2 pin
        # installs; require all-pairs bit-identity + zero pin misses +
        # gate pass. Extends AutotunePin with
        # CachingAutotuner.autotune_to_one_config/_coordinate_descent_tuning
        # hooks (triton.Config recorded per sha256(kernel_name+src+hints)).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25i_determinism.py \
            --iters "${TASK25I_ITERS:-0}" \
            --warmup "${TASK25I_WARMUP:-3}" \
            --tag "${TASK25I_TAG:-t25i}" $TASK25I_EXTRA ;;
    task25j)
        # Phase VI Task 25j: pin-replay faithfulness + adoption protocol.
        # 29534 verdict: the fully pinned system is in-process
        # DETERMINISTIC (pin_i2==pin_i3 bit-identical, zero misses), but
        # golden capture != pin replay (5/6 obs) and the pin replay FAILS
        # the revised gate (obs-A 0.0320). Q1: capture-vs-pin decision
        # equality (gemm_fp/pwfp/cache states) -> is the gap benchmark
        # perturbation of the capture install? Q2: pin-replay gate pass
        # rate over {capture->table->pin} iterations = adoption protocol.
        # B0: replay the 29534 golden table in this fresh process = the
        # true cross-process determinism test.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25j_probe.py \
            --iters "${TASK25J_ITERS:-6}" --tag "${TASK25J_TAG:-t25j}" ;;
    task25k)
        # Phase VI Task 25k: pinned-system adoption. 25j answered Q1
        # (capture-vs-pin decisions IDENTICAL, outputs differ => the
        # capture install's own benchmarks perturbed its numerics; pin
        # replay = clean numerics) and Q2 (pin-replay gate 1/6, iter A4
        # golden); B0 = fresh-process replay of the 29534 table
        # bit-matched its pin hashes (cross-process determinism).
        # This job: V = validate results/autotune_pin_denoise_t25jA4.json
        # (2 installs: bit-match 25j A4 hashes + revised gate + zero
        # misses), P = paired rotated perf base(reduce-overhead) vs
        # pin(MA+A4 table): ADOPTED iff median diff <= -0.3ms AND all
        # pin arms bit-match + gate.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25k_pin_adopt.py \
            --rounds "${TASK25K_ROUNDS:-5}" --iters "${TASK25K_ITERS:-30}" \
            --warmup "${TASK25K_WARMUP:-5}" --tag "${TASK25K_TAG:-t25k}" ;;
    task25l)
        # Phase VI Task 25l: autotune_pin plan-axis E2E acceptance.
        # 25k ADOPTED via manual wrapper installs; this validates the
        # PRODUCTION path (CompilePlan.autotune_pin -> execute_plan
        # installs the pin before region compile) + the AI-strategy
        # scope integration (ai-region/ai-full may set autotune_pin;
        # coupling to denoise.mode=max-autotune enforced; pin_table_info
        # enumerates real captured tables into the AI context).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25l_plan_e2e.py --tag "${TASK25L_TAG:-t25l}" ;;
    task25m)
        # Phase VI Task 25m: deterministic-pinning protocol replayed on
        # the B=2 workload (user directive: validate across different
        # workloads). B=2 changes every GEMM shape (denoise M=50->100,
        # vision B=1->2) so the A4 table cannot serve it — capture a
        # fresh table. A0 = base system B=2 (derive the per-obs
        # envelope; revised gate, NOT relaxed); C = adoption loop
        # {native capture -> table -> pin replay} <=6 attempts, gate
        # checked on the PIN replay (25j protocol); D = adopted table
        # 2 more replays, bit-identity + zero misses + gates.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25m_b2.py \
            --attempts "${TASK25M_ATTEMPTS:-6}" --tag "${TASK25M_TAG:-t25m}" ;;
    task25n)
        # Phase VI Task 25n: B=2 MA-bias attribution (25m: pin protocol
        # transfers but the MA winning family has a systematic obs-A
        # bias, 12/12 installs > 0.03). The pin serves recorded TIMINGS
        # (argmin wins) and every slot holds ALL candidates — so a
        # fidelity-aware selection policy is a pure table transform.
        # Arms (B=2, C5 table, envelope from 25m A0): full (expect
        # obsA~0.034) / cublas_gemm (triton_* penalized -> selector
        # picks cuBLAS family) / triton_gemm (sanity ~full). pw+pad+bmt
        # identical across arms. Readout: cublas_gemm obsA ~= base =>
        # triton mm/bmm templates are the bias source => fidelity-aware
        # pin candidate; ~= full => bias is on the pointwise side.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25n_attrib.py --tag "${TASK25N_TAG:-t25n}" ;;
    task25o)
        # Phase VI Task 25o: per-slot attribution of the B=2 MA obs-A
        # bias (25n: all-slots-cuBLAS removes it, 0.0340->0.0266).
        # 13 single-slot force-cuBLAS arms (only that slot's triton_*
        # timings penalized) rank the per-slot bias contribution;
        # delta >= ~0.005 => forced-cuBLAS candidates for the hybrid
        # fidelity-aware table (fast templates kept elsewhere).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25o_perslot.py --tag "${TASK25O_TAG:-t25o}" ;;
    task25p)
        # Phase VI Task 25p: fidelity-aware hybrid pin tables at B=2.
        # 25o ranked the bias slots (S01/S06/S07/S08); family switches
        # change the pw fusion set, so pw is RE-CAPTURED under the
        # hybrid GEMM selection (capture with transformed timings as
        # base). H1 = force top-4 slots, keep templates on S09-S12
        # (perf-preserving candidate); H2 = force all (25n gate-passing
        # fallback). On the first gate-passing deterministic table:
        # D = 2 replays bit-identity, P = paired perf vs base (5
        # rounds; cost/benefit, no pre-registered win threshold).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25p_hybrid.py \
            --rounds "${TASK25P_ROUNDS:-5}" --iters "${TASK25P_ITERS:-30}" \
            --warmup "${TASK25P_WARMUP:-5}" --tag "${TASK25P_TAG:-t25p}" ;;
    task25q)
        # Phase VI Task 25q: B=2 hybrid golden table acceptance mirrors.
        # S = pin_table_info surfaces workload/policy (selection-policy
        # axis formalized in table meta); X = cross-process replication
        # (2 fresh-process pin installs must bit-match the 29542 H1 pin
        # hashes + revised B=2 gate + zero misses/freezes/rebmks +
        # mutually identical — the 25k-V / 25j-B0 mirror); E = the
        # production plan axis (best-system plan + autotune_pin through
        # execute_plan, STRICT meta load — also validates the 25q
        # 'highest'->'high' meta fix for the manually-captured table).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25q_hybrid_e2e.py --tag "${TASK25Q_TAG:-t25q}" ;;
    task25r)
        # Phase VI Task 25r: pin_pipeline end-to-end validation at B=2.
        # ai_compiler/pin_pipeline.py encodes the 25m->25p hand chain
        # (envelope -> capture loop -> per-slot attribution -> hybrid
        # transform -> pw re-capture -> pin validation -> perf) as ONE
        # deterministic offline procedure. Run unattended: expected
        # outcome B (latency winners biased at B=2), pipeline derives
        # its own hybrid table. Pre-registered: PIPELINE_VALIDATED =
        # validation ok AND perf median <= -2.0ms (25p hand: -3.752).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25r_pipeline.py \
            --rounds "${TASK25R_ROUNDS:-3}" --iters "${TASK25R_ITERS:-30}" \
            --warmup "${TASK25R_WARMUP:-5}" --tag "${TASK25R_TAG:-t25r}" ;;
    task25s)
        # Phase VI Task 25s: isolate the pw side of the 29557 full-force
        # residual (all-GEMM-forced + re-captured pw = 0.0361 > gate,
        # while 25n's all-forced + LATENCY pw measured 0.0266). Arms:
        # A0 iter5 repro / A1 x2 all-forced + latency pw (fresh freezes,
        # 25n replication on this draw) / A2 derived repro. Readout:
        # A1~0.027 => re-captured pw carries the bias; A1~0.036 => pw
        # innocent, the draw's GEMM candidate sets do.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25s_pw_attrib.py --tag "${TASK25S_TAG:-t25s}" ;;
    task25t)
        # Phase VI Task 25t: cross-run numerics REGIME probe. 25m/29550
        # base B=2 bit-identical; 29557/29579 a SECOND stable regime
        # (base itself above the gate cap). Flip window 05:21-05:32 had
        # no model-path code change. This job: 2 fresh child processes
        # fingerprint checkpoint/HF files, params, inputs, eager outputs,
        # device; plus the cross-regime canary = pin-replay the committed
        # 25p golden table vs its 29542 REF hashes.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25t_regime.py --tag "${TASK25T_TAG:-t25t}" ;;
    task25u)
        # Phase VI Task 25u: physical-GPU / node-state regime probe.
        # 25t: weights/inputs/params stable within a job but the
        # committed-regime canary FAILS (25p golden replay != 29542
        # hashes, all 6 obs, zero-miss table-served selections in both
        # eras). Submit TWO instances CONCURRENTLY (each 1 GPU per
        # contract): compare physical board UUIDs, uptime/driver,
        # eager-hash baselines and canary results. UUIDs differ +
        # results differ => per-board numerics; equal results => node
        # state.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25u_probe.py --tag "${TASK25U_TAG:-t25u}" ;;
    task25v)
        # Phase VI Task 25v: FRESH-CACHE canary (shared-cache poisoning
        # hypothesis). 25t/25u ruled out weights/inputs/params/board/
        # driver/reboot/libs/selection; leading suspect = shared-disk
        # triton/inductor caches (writes in the 05:21-05:32 flip
        # window). Parent makes fresh EMPTY cache dirs under
        # artifacts/ and re-execs the child with them; child reruns
        # the 25u measurement (eager hashes + golden-table canary vs
        # 29542 REF). OLD hashes => poisoning confirmed; NEW hashes
        # => caches innocent; neither => third regime.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25v_freshcache.py --tag "${TASK25V_TAG:-t25v}" ;;
    task25w)
        # Phase VI Task 25w: fresh-cache run-to-run determinism. 25v
        # (29602): fresh cache => THIRD numerics state (A=eec48f00) +
        # structural delta (1165 pw lookups vs 54 warm, 15 pw freezes
        # = table-miss kernels with benchmark-decided winners). 3
        # children: A=fresh cache1, B=fresh cache2 (independent cold
        # compiles), C=reuses cache1 (warm-after-fresh). A==B =>
        # cache state decides => entry forensics; A!=B => nondeterminism
        # survives pinning => regimes are samples, fix = pw coverage.
        # Children also dump pw-freeze detail from the live pin object.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25w_fresh2x.py --tag "${TASK25W_TAG:-t25w}" ;;
    task25x)
        # Phase VI Task 25x: regime sampling + fresh-regime BASE
        # envelope. 25w: fresh==fresh==warm (656f1c9a) but 29602
        # (fresh, same code, eager preamble before canary) gave
        # eec48f00. Children: F1/F2/F3 fresh dirs (25w protocol),
        # P1 fresh dir WITH eager preamble (25v protocol — H2 test),
        # S1 shared cache (does 27898158 still reproduce?), BASE
        # fresh dir with NO pin = per-obs max_abs vs pre-install
        # eager (the gate number that unblocks pin_pipeline B=2).
        # Board UUIDs recorded per child.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25x_regime_sample.py --tag "${TASK25X_TAG:-t25x}" ;;
    task25y)
        # Phase VI Task 25y: compile-protocol validation. 25x: fresh +
        # EAGER PREAMBLE reproduced the 29542 REF canary EXACTLY
        # (4e39c86c) — model: autotune benchmark decisions for
        # unpinned kernels depend on GPU clock/warm state and are
        # cached; eager preamble => warm-clock decisions == old era.
        # Children: P2/P3 fresh+pinned+preamble (reproducibility x2),
        # B2 fresh+25r-exact plan_base (denoise=reduce-overhead, no
        # pin)+preamble => base envelope/gate under protocol, B3 same
        # without preamble (cold baseline), B4 SHARED cache+preamble
        # (today's deploy standing). Clock sampling per child.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25y_protocol.py --tag "${TASK25Y_TAG:-t25y}" ;;
    task25z)
        # Phase VI Task 25z: silent subset-drift forensics. 25x/25y
        # paradox: shared-cache canary (S1) runs zero-miss/zero-
        # freeze/zero-rebmk yet != old-era REF. Silent mode: a table
        # HIT only requires today's candidates ⊆ recorded slot — a
        # SUBSET still hits, but inductor's argmin over the smaller
        # set can pick a different winner. New AutotunePin.forensics
        # instrumentation compares served-vs-recorded winners on
        # every hit; children SH (shared cache) + FR (fresh+preamble)
        # run the golden canary with forensics on.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z_drift_forensics.py --tag "${TASK25Z_TAG:-t25z}" ;;
    task25z3)
        # Phase VI Task 25z3: pw FREEZE census + extended-table
        # determinism validation. Root cause found offline: canary
        # regime flips are carried by pw kernels NOT in the golden
        # table — their greedy/coordesc winner is timing-sampled and
        # persisted to .best_config (P1 vs w_cache1: identical SASS
        # 150/150, identical keydir multisets, DIFFERENT winners e.g.
        # XBLOCK 512/w8 vs 1024/w4 => reduction order => FP bits).
        # Shared-cache era flip: check_autotune_cache short-circuits
        # configs to [best] at codegen time, overriding the pin table.
        # Fixes: (1) check_autotune_cache bypass in pin/capture mode;
        # (2) pw census (hit/freeze kernel_name+config+name_in_table).
        # Children: FR (golden, census) -> parent builds extended table
        # -> FR2/FR3 (extended, two fresh runs: bit-identical <=>
        # deterministic pinning) -> SH (shared+extended+bypass).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z3_pw_census.py --tag "${TASK25Z3_TAG:-t25z3}" ;;
    task25z4)
        # Phase VI Task 25z4: gate validation of the PINNED
        # deterministic system. 25z3 establishes which table state is
        # deterministic (extended table => 0 freezes, two fresh runs
        # bit-identical); this job answers acceptance: does the frozen
        # system pass the NEVER-relaxed gate (obs-A < 0.03 absolute +
        # per-obs parity < max(0.03, base_env+0.005))? Children: BASE
        # (25r-exact plan_base, fresh+preamble, no pin => envelope) +
        # PIN (MA + --table pin, fresh+preamble => hashes + max_abs vs
        # the same eager ref). Cross-check: PIN hashes == 25z3 FR2/FR3.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z4_gate.py --tag "${TASK25Z4_TAG:-t25z4}" \
            --table "${TASK25Z4_TABLE:-}" ;;
    task25z5)
        # Phase VI Task 25z5: shared-vs-fresh cache-layer bisection
        # (25z3 residual). SH (shared+extended-table+bypass) still
        # gives 27898158 although pw is 1722/1722 table-served and
        # offline diffs show identical SASS (150/150) and identical
        # inductor contents (269/269) — runtime bisection: X0
        # shared+shared (control), X1 shared-ind+fresh-tri, X2
        # fresh-ind+shared-tri. Which layer flips the hash = carrier.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z5_cache_bisect.py --tag "${TASK25Z5_TAG:-t25z5}" ;;
    task25z6)
        # Phase VI Task 25z6: freeze-draw search subject to the
        # never-relaxed gate. 25z4: frozen system reproduces
        # bit-identically (PIN==FR2==FR3) but obs-A=0.030842 > 0.03
        # (bad-cluster band 0.0307-0.0332; gate sits INSIDE the
        # compiled-vs-eager error distribution). The 15 freeze
        # configs are timing draws — sample N fresh draws, each
        # child's canary run already executes its in-memory frozen
        # draw, so hash + per-obs max_abs come from the SAME run.
        # First gate-passing draw => results/task25z6_table_pass.json
        # (validate with 25z7: two independent fresh PIN runs).
        # Flat-high A across draws => error is GEMM/table-borne, not
        # freeze-borne => GEMM winner recapture is the next lever.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z6_draw_search.py --tag "${TASK25Z6_TAG:-t25z6}" \
            --draws "${TASK25Z6_DRAWS:-8}" ;;
    task25z5b)
        # Phase VI Task 25z5b: decisive carrier test. 25z5: shared
        # INDUCTOR dir is the carrier (X1 flip, X2 clean). Static
        # forensics: shared dir uniquely has aotautograd/ (225 stale
        # entries, torch._functorch AOTAutogradCacheEntry pickles) +
        # fxgraph/ (inert: FX_GRAPH_CACHE=0). AOT cache is gated by
        # TORCHINDUCTOR_AUTOGRAD_CACHE (default TRUE, never set in
        # env.sh) — NOT by TORCHINDUCTOR_FX_GRAPH_CACHE. A0 = X1
        # replica (control), A1 = A0 + TORCHINDUCTOR_AUTOGRAD_CACHE=0.
        # A1 == fce271f5 => AOT cache confirmed; fix = env.sh hygiene.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z5b_autograd_cache.py --tag "${TASK25Z5B_TAG:-t25z5b}" ;;
    task25z7)
        # Phase VI Task 25z7: validate the gate-passing frozen system.
        # 25z6 D1 (first draw) PASSES the gate: maxA=0.021984 < 0.03,
        # all 6 obs pass parity; 15 freeze slots frozen into
        # results/task25z6_table_pass.json (golden 55 -> 70 pw). Two
        # INDEPENDENT fresh runs (separate procs + cache dirs) with
        # the pass table must be: bit-identical to each other AND to
        # D1's recorded hashes, gate-passing, zero freezes.
        # PASS_DETERMINISTIC => unblocks pin_pipeline B=2 + folding.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z7_validate_pass.py --tag "${TASK25Z7_TAG:-t25z7}" \
            --table "${TASK25Z7_TABLE:-results/task25z6_table_pass.json}" ;;
    task25z8)
        # Phase VI Task 25z8: EMPIRICAL carrier identification.
        # X1-replica run (shared inductor + fresh triton + EXT table
        # + pin canary; expect 27898158) under a Python audit hook
        # that records every open()/os.open() under the shared
        # inductor dir => names the exact files the carrier serves
        # (or proves zero reads => carrier is not file reads).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_CACHE_DIR=/cluster/data/users/yjy/FlowSpec/cache/inductor
        export TRITON_CACHE_DIR=/cluster/data/users/yjy/FlowSpec/artifacts/task25z8_tri_${TASK25Z8_TAG:-t25z8}_$$
        mkdir -p "$TRITON_CACHE_DIR"
        export AUDIT_DIR=/cluster/data/users/yjy/FlowSpec/cache/inductor
        python benchmarks/task25z8_cache_audit.py \
            --json-out "results/task25z8_cache_audit_${TASK25Z8_TAG:-t25z8}.json" ;;
    task25z9)
        # Phase VI Task 25z9: validate the .kernel_perf carrier fix.
        # 25z8 audit: shared inductor dir feeds 215 stale .kernel_perf
        # fusion-benchmark timings => ComboKernel can_fuse flips =>
        # regime flip. Library fix (pin/capture bypasses .kernel_perf
        # read+write) mock-tested. K0 shared+EXT (expect fce271f5 =
        # carrier proven + fix works), K1 fresh+EXT (regression,
        # expect fce271f5), K2 shared+PASS table (expect e9a20612 +
        # gate reproduced = deploy-robust).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z9_kperf_fix.py --tag "${TASK25Z9_TAG:-t25z9}" ;;
    task25z10)
        # Phase VI Task 25z10: decisive carrier subset bisection.
        # 25z9 K0: .kernel_perf bypass did NOT flip the regime =>
        # not the carrier. Audit shows only .kernel_perf + .py read.
        # KA = subset with only shared *.kernel_perf (expect fresh),
        # KB = subset with only shared *.py (3121; if 27898158 =>
        # stale .py wrappers are the carrier). Subset dirs prebuilt.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z10_subset_bisect.py --tag "${TASK25Z10_TAG:-t25z10}" ;;
    task25z11)
        # Phase VI Task 25z11: family-spectrum bisection completion.
        # 25z10 NEITHER_SUBSET_CARRIES (.kernel_perf & .py each fresh).
        # Census: shared dir also holds 857 *.best_config + 225
        # aotautograd/ (extensionless, NOT covered by any bypass, NOT
        # gated by FX_GRAPH_CACHE). KC = only *.best_config, KD = only
        # aotautograd/. If KD=27898158 => aotautograd carrier (clean
        # fix: disable aotautograd cache in pin mode). If both fresh =>
        # emergent full-dir state => close with deploy constraint,
        # pivot to M=50 GEMM. Subset dirs prebuilt.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z11_family_bisect.py --tag "${TASK25Z11_TAG:-t25z11}" ;;
    task25z12)
        # Phase VI Task 25z12: M=50 denoise GEMM per-shape kernel
        # microbenchmark. ncu unavailable => profiling foundation from
        # torch.profiler kernel names + CUDA-event timing. For each M=50
        # denoise GEMM shape (Task 25 v4 census) + an M=768 size-law
        # control, paired eager cuBLAS vs torch.compile(max-autotune):
        # latency/TFLOPS/winner/top-kernel-name/numerics-delta. Confirms
        # the per-shape Triton-template win (adoptable deterministically)
        # and which shapes are NOT worth replacing. Light job (no model).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_CACHE_DIR=/cluster/data/users/yjy/FlowSpec/artifacts/task25z12_ind_${TASK25Z12_TAG:-t25z12}_$$
        mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
        python benchmarks/task25z12_m50_microbench.py --tag "${TASK25Z12_TAG:-t25z12}" ;;
    task25z13)
        # Phase VI Task 25z13: M=50 denoise GEMM fusion-opportunity STATIC
        # probe (the user's M=50 "重点" — operator fusion). 25z12 proved the
        # isolated microbenchmark is a dead end; runtime kernel attribution
        # is broken under CUDA graphs (Task 19/25: 0.6%). So answer the
        # fusion question STATICALLY (Task-25 precedent): reproduce the
        # best-system denoise IR path (static_cache + tf32 high + bf16 QK^T
        # + _capture_ir + per_request_licm), shape-prop, then walk the
        # CONSUMER chain of every M=50 bf16 GEMM node and classify post-GEMM
        # ops (view-like = fusible epilogue / elementwise = epilogue / gemm =
        # hard boundary). Explains WHY max-autotune fused only o_proj (its
        # template name encodes mm+permute+view) and whether down/QKV/q/
        # gate_up carry fusion opportunities Inductor missed. Read-only, no
        # timing, no gate. Light job (capture + fx, no inductor compile).
        python benchmarks/task25z13_m50_fusion_static.py \
            --batch "${TASK25Z13_BATCH:-1}" --tag "${TASK25Z13_TAG:-t25z13}" ;;
    task25z14)
        # Phase VI Task 25z14: M=50 denoise Inductor fusion-product census
        # (base reduce-overhead vs max-autotune, B=1). 25z13 showed all M=50
        # GEMM families carry fusible consumers but a STATIC census can't tell
        # whether Inductor REALIZES them; 25b's runtime census kept only
        # top-8 kernels + family aggregates. Inductor kernel NAMES encode the
        # fusion product (triton_tem_fused_*=GEMM+epilogue template,
        # triton_poi_fused_*=pointwise chain, cutlass_*wmma*=unfused cuBLASLt
        # GEMM). Paired full kernel-name census + base-vs-ma diff => which
        # 25z13 opportunities are realized vs missed. Read-only structural
        # diagnostic: no timing gate, no numerics gate.
        python benchmarks/task25z14_fusion_products.py \
            --batch "${TASK25Z14_BATCH:-1}" --tag "${TASK25Z14_TAG:-t25z14}" ;;
    task25z15)
        # Phase VI Task 25z15: pinned-A4 capstone — latency + fusion-structure
        # confirmation of the B=1 DETERMINISTIC system through the PRODUCTION
        # plan path (CompilePlan.autotune_pin=A4 table -> execute_plan).
        # 25l proved determinism+gate; 25z14 proved native MA wins ~-0.9ms
        # via 7 tem_fused kernels; the offline A4 analysis (§10.45) showed
        # the table's 7 Triton template winners map 1:1 to those kernels.
        # This census+latency run proves the PINNED install materializes the
        # 7 tem_fused kernels and keeps the win (paired base vs pin, B=1).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z15_pinned_capstone.py \
            --tag "${TASK25Z15_TAG:-t25z15}" ;;
    task25z16)
        # Phase VI Task 25z16: B=1 WORKLOAD REPLAY of the 25z3 pw-freeze
        # census protocol (task25z3 parameterized: --batch/--golden/
        # --ext-out/--ref-hash/--results-prefix; defaults = original B=2).
        # Trigger: 25l re-verification (job 29772, t25l3) FAILED on current
        # code — the post-25l library fixes (check_autotune_cache bypass
        # 57d3fbc + .kernel_perf bypass 1fd9463) force fresh fusion
        # benchmarks in pin mode; the A4 golden table (26 pw slots) no
        # longer covers the pw side (pw_lookups 51->4624, pw_freeze=2 =>
        # runtime-frozen pw winners => drift => obsC gate FAIL + hashes
        # != A4). Same disease 25z3 cured for B=2. Protocol: FR freeze
        # census (fresh cache + A4 golden + eager preamble) -> extended
        # table (A4 + FR freezes) -> FR2/FR3 two independent fresh runs
        # (bit-identity <=> deterministic) -> SH shared-cache comparison.
        # ref-hash = t25l3 (shared-cache) hashes: does the fresh-cache FR
        # draw reproduce the shared-cache draw? (informational)
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z3_pw_census.py \
            --tag "${TASK25Z16_TAG:-t25z16}" --batch 1 \
            --golden results/autotune_pin_denoise_t25jA4.json \
            --ext-out results/autotune_pin_denoise_t25z16_ext.json \
            --ref-hash '{"A": "908a38308db11753", "B": "1613c52dbd5555c4", "C": "6991428f496c3a13", "D": "4b7a1de03cf2157f", "E": "7d2ba2156faa5c95", "F": "5497871f1508b7b1"}' \
            --results-prefix task25z16_b1_pw_census ;;
    task25z17)
        # Phase VI Task 25z17: gate validation of the B=1 EXTENDED table
        # (task25z16b output: FR2==FR3 bit-identical, 0 freezes) through the
        # PRODUCTION plan path (25l parameterized --table/--ref-hashes).
        # Two deterministic regimes exist (25z16b): FR (fresh cache,
        # self-contained, hashes 02ca280b...) and SH (shared cache, serves
        # the A4-era gate-passing regime, hashes == REF_A4). Validate BOTH
        # via TASK25Z17_REGIME=fresh|shared. NOTE: the ref-hash JSON lives
        # IN THE CASE BODY, not in --export: sbatch --export splits
        # KEY=VALUE pairs on commas, which corrupts JSON values (jobs
        # 29776/29777 failed on exactly that).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        _REGIME="${TASK25Z17_REGIME:-fresh}"
        if [ "$_REGIME" = "fresh" ]; then
            _R="/cluster/data/users/yjy/FlowSpec/artifacts/task25z17_${TASK25Z17_TAG:-t25z17}_$$"
            mkdir -p "$_R/triton" "$_R/inductor" "$_R/xdg"
            export TRITON_CACHE_DIR="$_R/triton"
            export TORCHINDUCTOR_CACHE_DIR="$_R/inductor"
            export XDG_CACHE_HOME="$_R/xdg"
            _REF='{"A": "02ca280b52f1242f", "B": "3fc442d3d6bdd5f9", "C": "6a6f23c3c0226537", "D": "06277d00decbe8d6", "E": "fbcfca52e88ad306", "F": "f15b7ff66635b333"}'
        else
            _REF='{"A": "2da344061a2ff1b1", "B": "32bb98352f9dfe4a", "C": "e1df933d3c941244", "D": "ce74fc9813e08b8f", "E": "ed5e8b0b283026a4", "F": "e17efca27f583c1c"}'
        fi
        python benchmarks/task25l_plan_e2e.py \
            --tag "${TASK25Z17_TAG:-t25z17}" \
            --table results/autotune_pin_denoise_t25z16_ext.json \
            --ref-hashes "$_REF" ;;
    task25z18)
        # Phase VI Task 25z18: protocol x cache grid on the B=1 extended
        # table — what flips the draw and which draw passes the gate.
        # 25z16b/25z17 left 4 draws: REF_A4 (child-proc+shared, gate PASS
        # per t25l2), 02ca280b (child-proc+fresh, UNVALIDATED), 89f96c08
        # (25l-proc, fresh==shared, gate FAIL obsC 0.039026), 908a3830
        # (25l-proc+golden, FAIL). Grid: A2 reseed=0 shared (control,
        # expect 89f96c08) / B reseed=1 shared (expect REF_A4 if reseed is
        # the flip factor) / C reseed=1 fresh (expect 02ca280b; GATE FIRST
        # VALIDATION — candidate self-contained deliverable). Each arm =
        # fresh subprocess + gate_check + forensics census.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z18_protocol_grid.py \
            --tag "${TASK25Z18_TAG:-t25z18}" ;;
    task25z19)
        # Phase VI Task 25z19: separate the two confounded flip factors —
        # reseed vs job position (GPU warm-up). 25z18 left reseed and
        # position perfectly confounded (every pos>=2 run reseeded). Four
        # sequential children, each its OWN fresh cache dir (cache held
        # constant), reseed pattern [0,1,0,1] across positions 1..4.
        # H_pos: pos1=89f96c08 & pos>=2=02ca280b (warm-up drives it);
        # H_reseed: r0 children=89f96c08 & r1 children=02ca280b. Plus
        # observational fusion-benchmark forensics (TritonScheduling
        # benchmark_codegened_module/fused_nodes/combo_kernel) to diff the
        # fusion-decision call sets/ms across positions -> informs the
        # fusion-timing pin (.kernel_perf values keyed by source hash).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z19_separation.py \
            --tag "${TASK25Z19_TAG:-t25z19}" ;;
    task25z20)
        # Phase VI Task 25z20: FUSION-TIMING PIN — make the fusion
        # STRUCTURE deterministic. 25z19 located the residual
        # nondeterminism at the call level: the multi-template epilogue
        # fusion benchmark (TritonScheduling.benchmark_codegened_module,
        # 71-78 calls/run on 5 kernel sources = the M=50 denoise GEMM
        # epilogue fusions) is driven by LIVE GPU timings (25z8
        # .kernel_perf bypass -> fresh benchmark every compile; ms drifts
        # run-to-run, spread up to 2x; bcm call count tracks the draw).
        # autotune_pin.py now pins the benchmark TIMING per
        # source-content hash: CAP (ext table, empty fusion section)
        # freezes {hash: ms}; PIN1/PIN2 serve it (0 freezes expected) ->
        # fusion structure = f(table). Verdict: deterministic (PIN1==PIN2,
        # 0 freezes) + gate PASS => deliverable; deterministic + gate FAIL
        # => the 5-key timing space is the draw-search dimension.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z20_fusion_pin.py \
            --tag "${TASK25Z20_TAG:-t25z20}" ;;
    task25z21)
        # Phase VI Task 25z21: ROBUSTNESS grid for the fusion-timing-pin
        # deliverable (25z20: PIN1==PIN2==CAP==REF_A4, gate PASS, zero
        # benchmarks — but one job, one board, fresh caches, reseed=0
        # only). Child grid: R0F/R1F (fresh) + R0S/R1S (SHARED) x
        # reseed 0/1, all on the fusion table, each gate-checked with
        # fusion-freeze==0 + live-table-key-count==4 (5th-key detector).
        # Production arm: task25l_plan_e2e.py --table <fusion> (25l
        # protocol: phase_S, no reseed, shared cache, no forensics).
        # Verdict: ROBUST_DELIVERABLE iff grid + production both ok;
        # any new fusion key / drift => extend table + re-verify.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z21_robustness.py \
            --tag "${TASK25Z21_TAG:-t25z21}" ;;
    task25z22)
        # Phase VI Task 25z22: FINAL capstone on the fusion-pinned
        # deliverable — steady-state latency + full kernel census of the
        # REF_A4 system (base=reduce-overhead vs pin=max-autotune+fusion
        # table, paired in-process, 25z15 structure). v2 WIN rule (v1's
        # wall-latency gate mis-calibrated + stats captured pre-compile;
        # see harness docstring): tem_fused distinct>=7 & launches>=400 &
        # gpu_ms delta <=-0.5ms & zero misses & fusion freeze==0 &
        # fusion_lookups>0 & obsA<0.03 => FUSION_PIN_CAPSTONE_CONFIRMED.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z22_capstone_fusion.py \
            --tag "${TASK25Z22_TAG:-t25z22}" ;;
    task25z23)
        # Phase VI Task 25z23: fusion-STRUCTURE space search — the 4
        # pinned fusion timings fully determine the REF_A4 fusion
        # structure; perturbing key i's served ms (x0.001 force-fuse /
        # x1000 force-reject) flips its fuse decisions consistently ->
        # alternative structures -> alternative deterministic draws.
        # 9 gate-checked variants (BASE + 4 keys x lo/hi), per-variant:
        # draw, gate, per-obs margins (REF_A4=0.000512), new fusion keys
        # (structure extends table => stage-2 CAP), pw/GEMM coverage.
        # Candidate iff gate PASS + full coverage + margin > REF_A4;
        # stage 2 (census+latency) decides adoption.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z23_fusion_space.py \
            --tag "${TASK25Z23_TAG:-t25z23}" ;;
    task25z24)
        # Phase VI Task 25z24: EXHAUSTIVE GEMM search-space probe (M=50
        # denoise residual). 25z22 per-kernel analysis: the pin arm still
        # runs 592 launches/predict of the 32x32 wmma cuBLASLt family
        # (5.18ms/predict); 6/7 mm slots were WON by cuBLAS under the
        # DEFAULT search space. Lever:
        # max_autotune_gemm_search_space=EXHAUSTIVE (wider triton template
        # configs + splitK cap lifted). ONE job, TWO capture children with
        # fresh caches: cap_def (DEFAULT, control/noise floor) + cap_exh
        # (EXHAUSTIVE, signal). Per-slot argmin-ms comparison; FLIP iff
        # exhaustive beats the base winner by >10% (5-10% marginal).
        # Verdict FLIPS_FOUND -> stage 2 = full EXHAUSTIVE rebuild.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z24_exhaustive_probe.py \
            --tag "${TASK25Z24_TAG:-t25z24}" ;;
    task25z25)
        # Phase VI Task 25z25: EXHAUSTIVE B=1 rebuild stage 2a (25z24
        # FLIPS_FOUND follow-up). Per attempt THREE child roles on a
        # shared per-attempt cache: CAP_EXH (EXHAUSTIVE capture ->
        # build_table GEMM+pw) / FRZ (EXHAUSTIVE pin, GEMM+pw table, no
        # fusion -> freeze fusion_timings) / RP (EXHAUSTIVE pin, FULL
        # table -> deterministic 6-obs draw -> gate + fusion_freeze==0 +
        # zero misses/freezes/rebmks). Adopt first clean gate-PASS
        # (early-stop); retry up to max_attempts. Verdict
        # EXHAUSTIVE_GATE_PASS / _STABLE_GATE_FAIL / _VARYING_GATE_FAIL /
        # _INCONCLUSIVE. EXHAUSTIVE env injected for EVERY child (RP/FRZ
        # candidate sets must contain the EXHAUSTIVE winner).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z25_exhaustive_rebuild.py \
            --tag "${TASK25Z25_TAG:-t25z25}" \
            --max-attempts "${TASK25Z25_ATTEMPTS:-3}" ;;
    task25z26)
        # Phase VI Task 25z26: HYBRID per-slot attribution (25z25
        # EXHAUSTIVE_VARYING_GATE_FAIL follow-up). Determinism is solved
        # and EXHAUSTIVE perf is real (13/13 slots faster, 6 cuBLAS->triton
        # on the M=50 residual) but the gate binds on obsF. Per GEMM slot
        # pick EXHAUSTIVE (att3 winner) or DEFAULT (force DEF winner's
        # stored timing to min(others)*0.5). Phase 1 two group configs:
        # H_M50 (revert 7 triton->triton, KEEP 6 cuBLAS->triton M=50 win)
        # then H_triton7 (revert 6 cuBLAS->triton, KEEP 7 triton->triton).
        # Per config: build hybrid GEMM table (pw/fusion cleared) -> FRZ_h
        # (pin: GEMM served w/ forced winners, pw+fusion frozen live, dump
        # FULL table) -> RP_h (pin FULL table -> deterministic 6-obs ->
        # gate). Adopt first clean gate-PASS. Verdict HYBRID_M50_PASS /
        # _TRITON_PASS / _BOTH_PASS / _BOTH_FAIL / _INCONCLUSIVE. EXHAUSTIVE
        # env injected for every child (att3 candidate sets ARE the space).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z26_hybrid_attrib.py \
            --tag "${TASK25Z26_TAG:-t25z26}" ;;
    task25z27)
        # Phase VI Task 25z27: Phase 2 per-slot GREEDY recovery of the
        # M=50 cuBLAS->triton perf win (25z26 HYBRID_TRITON_PASS
        # follow-up). H_triton7 (7 triton->triton EXHAUSTIVE, 6 cuBLAS->
        # triton reverted) is the deterministic gate-PASS base; the 6
        # cuBLAS->triton M=50 denoise flips are the obsF drift source but
        # carry -33.5%..-16.0% per-slot wins. Greedy: sort the 6 cuBLAS
        # slots by perf-gain desc, add each back ONE AT A TIME on top of
        # the current revert set R (build hybrid(R-{S}) -> FRZ_h -> RP_h),
        # keep iff clean + gate PASS, else skip. Result = largest
        # perf-ordered gate-safe subset. Verdict GREEDY_RECOVERED_k /
        # _NO_RECOVERY / _INCONCLUSIVE. Reuses 25z26 child/build_hybrid
        # via import; EXHAUSTIVE env injected for every child.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z27_hybrid_greedy.py \
            --tag "${TASK25Z27_TAG:-t25z27}" ;;
    task25z28)
        # Phase VI Task 25z28: Stage 2b capstone (25z27 greedy follow-up).
        # Robustness + perf for the FINAL deterministic EXHAUSTIVE-hybrid
        # pin table. V = N fresh-process pin replays bit-identical + zero
        # benchmarks (misses/pw_freeze/rebmk/fusion_freeze==0) + gate PASS
        # + obsA==ref (cross-job canary); P = paired rotated steady-state
        # latency vs reduce-overhead. ROBUST_ADOPTED stamps the table's
        # meta.gate_verified + policy (-> AI-searchable via
        # ai_strategy.pin_table_info). EXHAUSTIVE search space REQUIRED
        # (hybrid kept-slot triton winners are only runtime candidates
        # under EXHAUSTIVE; default space -> pin miss -> nondeterminism).
        # TASK25Z28_TABLE / TASK25Z28_REF_HASH set at submit from the 25z27
        # adopted table + its RP golden hash.
        # TASK25Z28_BASE_TABLE (optional): paired A/B baseline pin table
        # instead of the reduce-overhead baseline (e.g. a 25z31 reallocated
        # table vs the stamped H_triton7).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        extra_args=()
        if [ -n "${TASK25Z28_BASE_TABLE:-}" ]; then
            extra_args=(--base-table "$TASK25Z28_BASE_TABLE")
        fi
        python benchmarks/task25z28_capstone.py \
            --table "${TASK25Z28_TABLE:?set TASK25Z28_TABLE}" \
            --ref-hash "${TASK25Z28_REF_HASH:-}" \
            --policy "${TASK25Z28_POLICY:-exhaustive_hybrid}" \
            --workload "${TASK25Z28_WORKLOAD:-B=1}" \
            --rounds "${TASK25Z28_ROUNDS:-5}" \
            --iters "${TASK25Z28_ITERS:-30}" \
            --warmup "${TASK25Z28_WARMUP:-5}" \
            --replays "${TASK25Z28_REPLAYS:-3}" \
            --win-ms "${TASK25Z28_WIN_MS:--0.3}" \
            "${extra_args[@]}" \
            --tag "${TASK25Z28_TAG:-t25z28}" ;;
    task25z29)
        # Phase VI Task 25z29: NON-ARGMIN gate-safe triton-template probe
        # (25z27 GREEDY_NO_RECOVERY follow-up). 25z27 tested ONLY the
        # EXHAUSTIVE argmin (fastest) triton template per cuBLAS-reverted
        # M=50 slot: 0/6 gate-pass, but margins were razor-thin (g4 obsC
        # +0.000055 over). The gate error is driven by the template's TILE
        # SHAPE + accumulation order (rounding vs cuBLAS wmma), not
        # monotonically by "Triton-ness" — a DIFFERENT (non-argmin) tile can
        # round closer to cuBLAS. This probe tests tile-diverse NON-argmin
        # EXHAUSTIVE templates on the 3 most-promising slots (g4 thinnest
        # margin, g1 2nd, g0 largest gain) x 2 candidates each = 6 FRZ+RP
        # runs. Candidate picked offline from att3 (faster than cuBLAS,
        # dedup on BLOCK_M/N/K since num_warps/stages don't change rounding;
        # no split-K candidates exist). Per candidate: build hybrid (revert
        # the OTHER 5 cuBLAS slots, force THIS slot to the specific candidate)
        # -> FRZ (re-freeze pw+fusion) -> RP (deterministic 6-obs -> gate).
        # Verdict RECOVERY_FOUND_k / NO_RECOVERY_NONARGMIN / _INCONCLUSIVE.
        # Reuses 25z26 build/FRZ/RP child via import; EXHAUSTIVE env per child
        # (the forced candidate is an EXHAUSTIVE template; default space ->
        # pin miss -> nondeterminism).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z29_nonargmin_probe.py \
            --tag "${TASK25Z29_TAG:-t25z29}" ;;
    task25z30)
        # Phase VI Task 25z30: B=1 per-slot OBS error-budget attribution on
        # H_triton7 (B=1 analog of Task 25o) + cross-slot error-budget
        # REALLOCATION feasibility map. The never-relaxed gate is a shared
        # budget: the 7 EXHAUSTIVE KEEP tiles consume +0.004855 obsC total,
        # while the gate-blocked g4 cuBLAS->triton flip needs only +0.000200
        # (over the 0.035014 ceiling by +0.000055, perf gain ~0.3ms). If a
        # KEEP slot's EXHAUSTIVE tile contributes >= its shortfall over its
        # DEFAULT tile, reverting that slot EXHAUSTIVE->DEFAULT frees budget
        # and the reallocation can be NET POSITIVE without touching the
        # gate. Arms: canary RP over the stamped FULL table (must reproduce
        # obsA 0bbe4907db1c94c4) + 7 single-slot reverts (force each KEEP
        # slot's DEFAULT winner; the other 6 KEEP stay EXHAUSTIVE) -> FRZ
        # (re-freeze pw+fusion) -> RP (deterministic 6-obs). Delta map +
        # per-flip-target funder list (strict/safe thresholds). Verdict
        # BUDGET_MAP_COMPLETE / NO_BUDGET_HEADROOM / _INCONCLUSIVE.
        # Reuses 25z26 build/FRZ/RP child + 25z29 build_hybrid_force via
        # import; EXHAUSTIVE env injected per child (25z26 _spawn).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z30_budget_attrib.py \
            --tag "${TASK25Z30_TAG:-t25z30}" ;;
    task25z31)
        # Phase VI Task 25z31: cross-slot error-budget REALLOCATION capstone
        # (25z30 BUDGET_MAP_COMPLETE follow-up). Screen (flip, funder) combo
        # tables — flip slot serves its att3 EXHAUSTIVE argmin (cuBLAS->
        # triton), funder slot reverts EXHAUSTIVE->DEFAULT (freeing its obs
        # budget contribution) — via FRZ+RP+never-relaxed gate; the best
        # net-est PASSing combo goes to the 25z28 capstone (V: 3 fresh-process
        # replays bit-identical + gate; P: paired rotated rounds vs the
        # stamped H_triton7 table via --base-table, isolating the
        # reallocation's net perf effect). 25z30 delta map + additive
        # 6-obs combo scan selected: a5(f32_50_32_720)+g4 (only combo with
        # feasible D under additive; net est +0.307ms), a6(f32_50_720_32)+g4
        # (best-F C-funder; +0.303ms), a0(bmm_241_12096)+g4 (bmm family
        # control; +0.197ms). All three flip g4: the only flip with a viable
        # funding path (g0/g2/g3 need delta_F <= -0.0031..-0.0039; the best
        # single-slot F freeing is -0.0011). Verdict REALLOC_ADOPTED /
        # _NO_WIN / _NO_GATE / _V_FAIL / _INCONCLUSIVE.
        # TASK25Z31_REALLOC overrides the pair list (JSON, inline or file).
        # The default is assigned single-quoted: an escaped-JSON default
        # inside "${VAR:-...}" loses the first object's closing `}` (bash
        # word-parser quirk — reproduced in the 29893 failure).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        if [ -z "${TASK25Z31_REALLOC:-}" ]; then
            TASK25Z31_REALLOC='[{"flip": "bf16_50_720_4096", "funder": "f32_50_32_720"}, {"flip": "bf16_50_720_4096", "funder": "f32_50_720_32"}, {"flip": "bf16_50_720_4096", "funder": "bf16_15_50_241_12096"}]'
        fi
        # Capstone protocol hooks (25z34): TASK25Z31_ROUNDS / _REPLAYS /
        # _WIN_MS override the 25z28 capstone defaults (5/3/-0.05). 25z33
        # showed n=5 is underpowered for a ~-0.09ms effect (29896 median
        # -0.047 borderline; the pre-registered n=13 confirmation 29899
        # gave -0.089, 12/13 wins), so powered runs pass --rounds 13.
        python benchmarks/task25z31_reallocation.py \
            --tag "${TASK25Z31_TAG:-t25z31}" \
            --rounds "${TASK25Z31_ROUNDS:-5}" \
            --replays "${TASK25Z31_REPLAYS:-3}" \
            --win-ms "${TASK25Z31_WIN_MS:--0.05}" \
            --realloc "$TASK25Z31_REALLOC" ;;
    task25z32)
        # Phase VI Task 25z32: surgical 2-slot table — PURE-delta
        # attribution of the a5+g4 reallocation, no FRZ, no draw variance.
        # H_triton7 FULL table base (pw/fusion freezes kept byte-identical)
        # + ONLY the g4 (gate_up cuBLAS->triton) and a5 (time_mlp-in
        # EXHAUSTIVE->DEFAULT) slot candidate dicts replaced with the
        # 29894-draw orphan's. RP probe (~6min) answers: (a) does H_triton7's
        # freeze stay clean under the slot change (fusion-cascade test),
        # (b) pure 2-slot obs vs additive prediction (C 0.031818 pass /
        # D 0.037031 razor / F 0.031876 violation). If clean+gate ->
        # capstone V(3 replays+ref-hash)+P(5 paired rounds vs H_triton7,
        # win rule median <= -0.05ms). Verdicts: SURGICAL_ADOPTED /
        # _NO_WIN / _GATE_FAIL / _NOT_CLEAN / _V_FAIL / _INCONCLUSIVE.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25z32_surgical.py \
            --tag "${TASK25Z32_TAG:-t25z32}" ;;
    task25z36)
        # Phase VII Task 25z36: B=2 EXHAUSTIVE adoption loop — FIRST STAGE
        # of the B=2 workload-table pivot (§10.71/10.72: the B=1 M=50 flip
        # space converged on t25z33_realloc and closed with data). Exact
        # mirror of task25z25 with FLOWSPEC_BATCH=2 (the 25z25 harness is
        # B-parameterized: obs construction B, envelope source/key, adopted
        # table path; B=1 default behavior bit-identical). B=2 envelope =
        # task25m_b2 A0_base.envelope (ceilings A<0.03, B<0.03,
        # C<0.033893, D<0.03, E<0.032573, F<0.037088 — F LOOSER and C
        # TIGHTER than B=1); adopted table ->
        # results/autotune_pin_b2_t25z25_exh.json (workload=B=2 stamped).
        # Per attempt CAP_EXH/FRZ/RP on a shared cache; adopt the first
        # clean gate-PASS (early-stop); up to TASK25Z36_ATTEMPTS draws.
        # All-fail verdicts: EXHAUSTIVE_STABLE_GATE_FAIL (deterministic
        # miss -> hybrid needed) / EXHAUSTIVE_VARYING_GATE_FAIL (more
        # attempts / hybrid / close). Stage 2 (if needed) = B=2 hybrid
        # (25z26-style; needs B-parameterization + a B=2 DEFAULT table).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export FLOWSPEC_BATCH=2
        python benchmarks/task25z25_exhaustive_rebuild.py \
            --tag "${TASK25Z36_TAG:-t25z36}" \
            --max-attempts "${TASK25Z36_ATTEMPTS:-3}" ;;
    task25z37)
        # Phase VII Task 25z37: B=2 HYBRID attribution (stage-2 fallback of
        # the B=2 pivot, §10.73/10.74) — the 25z26 hybrid harness, now
        # B-parameterized (FLOWSPEC_BATCH=2: task25m envelope/key,
        # table_iter5 DEFAULT reference, REF_A4 skipped, B=2 adopted-table
        # path; B=1 default behavior unchanged). Config order H_triton7
        # FIRST (revert the 3 cuBLAS-DEF slots, keep the 10 triton-DEF
        # template swaps — 71% of the predicted EXH gain; B=1 precedent:
        # swaps gate-safe) then H_M50 (revert swaps, keep the 2 flips).
        # REQUIRES TASK25Z37_EXH_TABLE = a t25z36 B=2 EXHAUSTIVE capture
        # gemm_pw_table.json (no default — the att choice is explicit).
        # Offline-verified: both configs build+verify (3/3, 10/10 forced,
        # 0 mismatches) against the att1 capture; all 13 DEF winners are
        # present in the EXH candidate sets.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export FLOWSPEC_BATCH=2
        python benchmarks/task25z26_hybrid_attrib.py \
            --tag "${TASK25Z37_TAG:-t25z37}" \
            --exh-table "${TASK25Z37_EXH_TABLE}" ;;
    task25z38)
        # Phase VII Task 25z38: B=2 EXHAUSTIVE + H1 bias-slot constraint
        # (gate attempt after 25z36 EXHAUSTIVE_VARYING_GATE_FAIL, §10.75).
        # 25o per-slot attribution: the B=2 obsA bias lives in 4 triton
        # GEMM slots (S01/S06/S07/S08, delta_obsA >= 0.0015); the 25p H1
        # policy (force cuBLAS there) PASSES the gate at -3.75ms.
        # Hypothesis: the EXH A/B violations are driven by those slots —
        # constraining them on top of each 25z36 capture while keeping
        # the EXHAUSTIVE argmin templates in the other 9 slots should
        # pass the never-relaxed gate AND keep the template perf win.
        # Constrained tables pre-built + verified offline
        # (scripts/b2_exh_h1_build.py -> artifacts/task25z38/exh_h1_att*.json);
        # harness re-verifies, then FRZ->RP per variant (25z26 machinery,
        # B=2), early-stop on first clean gate PASS ->
        # results/autotune_pin_b2_t25z38_exh_h1.json (stamped).
        # NOTE: --export splits on commas — pass variants via the script
        # default or TASK25Z38_VARIANTS without commas in --export.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export FLOWSPEC_BATCH=2
        python benchmarks/task25z38_exh_h1.py \
            --tag "${TASK25Z38_TAG:-t25z38}" \
            --variants "${TASK25Z38_VARIANTS:-att1,att2,att3}" ;;
    task25z39)
        # Phase VII Task 25z39: B=2 capstone of the EXH+H1 adopted table
        # (25z38 EXH_H1_ADOPTED, §10.78). Reuses task25z28_capstone.py
        # (B-parameterized via FLOWSPEC_BATCH): V = 3 fresh-process pin
        # replays bit-identical + gate + clean + cross-job ref-hash
        # (golden d83f056284da2262 from the 29904 RP draw); P = paired
        # rotated rounds, EXH+H1 vs the H1_top4 table (current B=2
        # deliverable, -3.75ms vs base). Pre-registered win-ms = -0.05:
        # ROBUST_ADOPTED -> EXH+H1 = new B=2 deliverable (stamped);
        # ROBUST_PERF_NEG -> deliverable stays H1_top4, EXH+H1 archived
        # as gate-safe mechanism evidence. EXHAUSTIVE required (EXH
        # kept-slot winners are EXHAUSTIVE-only candidates; H1_top4
        # winners are default-space subset -> present under EXHAUSTIVE).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_BATCH=2
        python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --base-table results/autotune_pin_denoise_t25pB2H1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint \
            --workload B=2 \
            --tag "${TASK25Z39_TAG:-t25z39}" \
            --rounds "${TASK25Z39_ROUNDS:-5}" \
            --iters "${TASK25Z39_ITERS:-30}" \
            --warmup "${TASK25Z39_WARMUP:-5}" \
            --replays "${TASK25Z39_REPLAYS:-3}" \
            --win-ms "${TASK25Z39_WIN_MS:--0.05}" ;;
    task25z40)
        # Phase VII Task 25z40: task25z39 V_FAIL root-cause ISOLATION
        # (diagnostic, pre-registered in §10.79). 25z39 facts: the EXH+H1
        # table replayed deterministically (8 arms bit-identical, fully
        # table-served: 400/400 GEMM + 404/404 pw + 200/200 fusion +
        # 336/336 pad, ZERO native fallback) yet its hash diverged from
        # the golden d83f056284da2262 produced by the 25z38 RP child;
        # B=1 precedent says the child-vs-capstone env gap alone is NOT
        # fatal (25z28 capstone reproduced its golden bit-identically).
        # Arm 1: capstone V-only (1 replay, no P rounds — the 25z39 P
        # base arm was INVALID anyway: H1_top4 under EXHAUSTIVE = 113
        # misses/13 rebmks) with FRESH per-job cache dirs (child-env
        # equivalent) + --forensics + ref-hash canary.
        # Arm 2: h26 child RP rerun against the SAME full_table.json in
        # fresh cache dirs (golden-stability control; h26.child now dumps
        # forensics too).
        # Interpretation: arm1==d83f -> warm SHARED cache state caused the
        # divergence; arm1==6733 & arm2==d83f -> the child env is the
        # outlier; forensics (served-vs-recorded winners, subset flags, pw
        # census) pinpoint decision-level drift in either case.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_BATCH=2
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z40_${TASK25Z40_TAG:-t25z40}_$$
        mkdir -p "$_R/cap/triton" "$_R/cap/inductor" "$_R/cap/xdg" \
                 "$_R/child/triton" "$_R/child/inductor" "$_R/child/xdg"
        echo "=== task25z40 arm1: capstone V-only, fresh caches, forensics ==="
        rc1=0
        ( export TRITON_CACHE_DIR="$_R/cap/triton" \
                  TORCHINDUCTOR_CACHE_DIR="$_R/cap/inductor" \
                  XDG_CACHE_HOME="$_R/cap/xdg"
          python benchmarks/task25z28_capstone.py \
              --table results/autotune_pin_b2_t25z38_exh_h1.json \
              --ref-hash d83f056284da2262 \
              --policy exh_h1_constraint \
              --workload B=2 \
              --tag "${TASK25Z40_TAG:-t25z40}" \
              --replays "${TASK25Z40_REPLAYS:-1}" \
              --rounds 0 \
              --forensics ) || rc1=$?
        echo "=== task25z40 arm1 rc=$rc1 ==="
        echo "=== task25z40 arm2: h26 child RP rerun (golden stability) ==="
        rc2=0
        ( export TRITON_CACHE_DIR="$_R/child/triton" \
                  TORCHINDUCTOR_CACHE_DIR="$_R/child/inductor" \
                  XDG_CACHE_HOME="$_R/child/xdg"
          python benchmarks/task25z26_hybrid_attrib.py --child --role RP \
              --table /cluster/data/users/yjy/FlowSpec/artifacts/task25z26_t25z38_H1exh_att1_1797025718/full_table.json \
              --json-out "$_R/child/child_rerun_RP.json" ) || rc2=$?
        echo "=== task25z40 arm2 rc=$rc2 ==="
        echo "=== task25z40 done: artifacts=$_R ===" ;;
    task25z41)
        # Phase VII Task 25z41: shared-cache culprit isolation (2x2
        # factorial, follow-up to task25z40 which CONFIRMED H1: fresh
        # caches reproduce golden d83f056284da2262 gate PASS via the
        # capstone path, and the h26 child rerun is stable — so the
        # 25z39 V_FAIL was caused by the warm SHARED cache dirs).
        # Which one? Arm A = exact 25z39 env (shared/shared, expect
        # 6733d9122218f92c reproduction); arm B = shared inductor +
        # FRESH triton; arm C = fresh inductor + shared triton. XDG
        # stays shared (as in 25z39) in all arms. Fresh/fresh = golden
        # already measured (25z40 arm1). Every arm: capstone V-only +
        # forensics + ref-hash canary. Interpretation: B==golden &
        # C==6733 -> triton file cache is the culprit; B==6733 &
        # C==golden -> inductor dir; both diverge -> interaction;
        # forensics (pw key sets / event multiplicities / GEMM drift)
        # pinpoint the decision-level divergence per arm.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_BATCH=2
        _SH_IND=/cluster/data/users/yjy/FlowSpec/cache/inductor
        _SH_TRI=/cluster/data/users/yjy/FlowSpec/cache/triton
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z41_${TASK25Z41_TAG:-t25z41}_$$
        mkdir -p "$_R/b_tri" "$_R/c_ind"
        echo "=== task25z41 arm A: shared/shared (25z39 repro) ==="
        rcA=0
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z41_a" --replays 1 --rounds 0 --forensics ) || rcA=$?
        echo "=== task25z41 arm A rc=$rcA ==="
        echo "=== task25z41 arm B: shared inductor + FRESH triton ==="
        rcB=0
        ( export TRITON_CACHE_DIR="$_R/b_tri"
          python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z41_b" --replays 1 --rounds 0 --forensics ) || rcB=$?
        echo "=== task25z41 arm B rc=$rcB ==="
        echo "=== task25z41 arm C: FRESH inductor + shared triton ==="
        rcC=0
        ( export TORCHINDUCTOR_CACHE_DIR="$_R/c_ind"
          python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z41_c" --replays 1 --rounds 0 --forensics ) || rcC=$?
        echo "=== task25z41 arm C rc=$rcC ==="
        echo "=== task25z41 done: artifacts=$_R ===" ;;
    task25z42)
        # Phase VII Task 25z42: worker .best_config leak FIX validation.
        # Root cause (25z41 + torch 2.9.1 source): the triton compile
        # worker (SubprocPool = subprocess.Popen, fresh interpreter) runs
        # the @pointwise decoration itself -> original check_autotune_cache
        # -> AutotuneCache.read_best reads <inductor_dir>/*.best_config
        # (autotune_local_cache DEFAULT ON; 857 stale files in the shared
        # dir, 462 found_by_coordesc=true) -> configs shrink to [stale] ->
        # pickled single-launcher autotuner -> parent atoc never fires;
        # coordesc entries skip even the cdt hook (13 silent prefill pw
        # kernels). FIX: config.autotune_local_cache=False at pin install +
        # capstone startup; the flag rides codegen-baked inductor_meta into
        # the worker (no env-var mapping exists).
        # Arm A = EXACT 25z41 arm-A env (shared caches, no overrides) —
        # expect golden d83f056284da2262 + gate PASS + pw keys=40 +
        # atoc events > 0 (worker ships full candidate lists again).
        # Arm B = B=1 generalization (25z26_hybrid table, fresh-cache
        # golden 0bbe4907db1c94c4, 3/3 replays identical) under the same
        # shared env — expect 0bbe4907db1c94c4 + gate PASS.
        # Pre/post .best_config census: a fixed run must ADD ZERO entries
        # (save_cache_hook=None once AutotuneCache.create returns None).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        _BC_CFG=$(ls /cluster/data/users/yjy/FlowSpec/cache/inductor/*/*.best_config 2>/dev/null | wc -l)
        echo "=== task25z42 .best_config census BEFORE: $_BC_CFG ==="
        export FLOWSPEC_BATCH=2
        echo "=== task25z42 arm A: B=2 exact 25z41-armA env + fix ==="
        rcA=0
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z42_a" --replays 1 --rounds 0 --forensics ) || rcA=$?
        echo "=== task25z42 arm A rc=$rcA ==="
        _BC_CFG2=$(ls /cluster/data/users/yjy/FlowSpec/cache/inductor/*/*.best_config 2>/dev/null | wc -l)
        echo "=== task25z42 .best_config census AFTER arm A: $_BC_CFG2 (delta $((_BC_CFG2 - _BC_CFG))) ==="
        export FLOWSPEC_BATCH=1
        echo "=== task25z42 arm B: B=1 generalization (t25z26_hybrid) ==="
        rcB=0
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_denoise_t25z26_hybrid.json \
            --ref-hash 0bbe4907db1c94c4 \
            --policy exhaustive_hybrid --workload B=1 \
            --tag "t25z42_b" --replays 1 --rounds 0 --forensics ) || rcB=$?
        echo "=== task25z42 arm B rc=$rcB ==="
        _BC_CFG3=$(ls /cluster/data/users/yjy/FlowSpec/cache/inductor/*/*.best_config 2>/dev/null | wc -l)
        echo "=== task25z42 .best_config census AFTER arm B: $_BC_CFG3 ==="
        echo "=== task25z42 done ===" ;;
    task25z43)
        # Phase VII Task 25z43: private inductor-cache isolation — FIX
        # VALIDATION (factorial). 25z42 (job 29908) both arms V_FAIL: A
        # bcec5b8f77f44533 (B=2), B 2b0e03ea886bb0fd (B=1) — the atlc=False
        # leak kill worked mechanically (census delta=0, atoc re-armed, pw
        # lookups restored, zero silent kernels) yet BOTH hashes are new.
        # Root-cause re-analysis (25z42 forensics + shared-cache module
        # census + torch 2.9.1 source):
        #  * The FLAG IS INNOCENT: 25z39-era module 3f/4z (atlc=TRUE,
        #    shared dir) carries the IDENTICAL 26pw+13tem template stem set
        #    as 25z42_a's vu/7v — structure drift exists under BOTH flags.
        #  * Structure = f(compile-time autotune winners): tem kernels bake
        #    config_args into the module source; TritonTemplateCaller.
        #    hash_key = name + template-module PyCodeCache key
        #    (select_algorithm.py:2002). Shared-dir contamination ->
        #    template-vs-ATen flips -> cascade (25z42_a: 13 GEMM
        #    partial-slot rebmks + 8 fusion freezes + 26 pw freezes;
        #    25z41_a: the 13 missing hooked kernels are ALL prefill/small
        #    graphs — worker .best_config leak, denoise 27/27 hooked).
        #  * FRESH INDUCTOR DIR = proven golden condition: 25z40 arm1
        #    (all-fresh) AND 25z41 armC (fresh-ind + shared-triton) both
        #    reproduce d83f V_OK; every shared-dir run diverged
        #    (25z39 / 25z41_a=6733 / 25z42_a=bcec), under both flags.
        # FIX: capstone creates a PRIVATE fresh TORCHINDUCTOR_CACHE_DIR at
        # process startup — SubprocPool is lru_cache(1) (workers inherit
        # env at first pool creation) so the redirect MUST precede any
        # compile; triton cubin cache stays shared (25z41 armC proved
        # benign). Factorial isolates the residual flag variable:
        #   arm A: B=2 kill=true  (atlc=False + private dir)
        #   arm B: B=2 kill=false (atlc=True  + private dir)
        #   arm C: B=1 kill=true  (golden 0bbe4907db1c94c4)
        #   arm D: B=1 kill=false (golden 0bbe4907db1c94c4)
        # Pre-registered (golden B=2=d83f056284da2262; gate never relaxed):
        #   A&B golden -> dir isolation sufficient, flag neutral -> final
        #     fix = private dir + flag on (defense in depth); promote.
        #   !A&B golden -> flag meta-change has side effects -> revert
        #     flag (final fix = private dir + atlc default).
        #   A&!B golden -> flag unexpectedly needed -> keep flag + dir.
        #   !A&!B golden -> dir isolation insufficient -> escalate via the
        #     NEW miss_detail dump (pin_stats miss keys / partial vs absent).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z43_${TASK25Z43_TAG:-t25z43}_$$
        mkdir -p "$_R"
        export FLOWSPEC_PIN_CACHE_BASE="$_R"
        echo "=== task25z43 factorials; private-cache base $_R ==="
        rcA=0; rcB=0; rcC=0; rcD=0
        echo "=== task25z43 arm A: B=2 kill-local-cache=true ==="
        export FLOWSPEC_BATCH=2
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z43_a" --replays 1 --rounds 0 --forensics \
            --kill-local-cache true ) || rcA=$?
        echo "=== task25z43 arm A rc=$rcA ==="
        echo "=== task25z43 arm B: B=2 kill-local-cache=false ==="
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z43_b" --replays 1 --rounds 0 --forensics \
            --kill-local-cache false ) || rcB=$?
        echo "=== task25z43 arm B rc=$rcB ==="
        echo "=== task25z43 arm C: B=1 kill-local-cache=true ==="
        export FLOWSPEC_BATCH=1
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_denoise_t25z26_hybrid.json \
            --ref-hash 0bbe4907db1c94c4 \
            --policy exhaustive_hybrid --workload B=1 \
            --tag "t25z43_c" --replays 1 --rounds 0 --forensics \
            --kill-local-cache true ) || rcC=$?
        echo "=== task25z43 arm C rc=$rcC ==="
        echo "=== task25z43 arm D: B=1 kill-local-cache=false ==="
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_denoise_t25z26_hybrid.json \
            --ref-hash 0bbe4907db1c94c4 \
            --policy exhaustive_hybrid --workload B=1 \
            --tag "t25z43_d" --replays 1 --rounds 0 --forensics \
            --kill-local-cache false ) || rcD=$?
        echo "=== task25z43 arm D rc=$rcD ==="
        echo "=== task25z43 done: artifacts=$_R ===" ;;
    task25z44)
        # Phase VII Task 25z44: B=2 paired perf capstone — EXH+H1 vs
        # reduce-overhead under the FINAL robust fix (private fresh
        # inductor cache dir + atlc default; 25z43 verdict §10.83).
        # Pre-registered win rule (capstone protocol, unchanged since
        # 25z28): median over 5 rotated paired rounds of
        # (hybrid p50A - base p50A) <= -0.3ms AND V_OK (1 fresh pin
        # replay bit-identical to golden d83f056284da2262 + _clean
        # + gate PASS, never-relaxed). ROBUST_ADOPTED => the capstone
        # stamps meta.policy/workload/gate_verified into the table =>
        # EXH+H1 becomes the B=2 deliverable (frozen rule satisfied:
        # env-independent V_OK + perf win). ROBUST_PERF_NEG => EXH+H1
        # stays a candidate; B=2 deliverable decision stays with the
        # DEFAULT-space reference; no deliverable promotion.
        # Env: FX_GRAPH_CACHE=0 + EXHAUSTIVE (required for hybrid kept
        # winners — same protocol as the 25z28 B=1 -1.497ms win);
        # --kill-local-cache=false EXPLICIT (25z43: the flag is toxic;
        # the private dir is the fix); FLOWSPEC_PIN_CACHE_BASE points
        # at the artifact dir so the private cache is forensically
        # inspectable afterwards.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z44_${TASK25Z44_TAG:-t25z44}_$$
        mkdir -p "$_R"
        export FLOWSPEC_PIN_CACHE_BASE="$_R"
        export FLOWSPEC_BATCH=2
        echo "=== task25z44 B=2 paired perf; artifact dir $_R ==="
        rc=0
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z44" --replays 1 --rounds 5 --forensics \
            --kill-local-cache false ) || rc=$?
        echo "=== task25z44 rc=$rc; artifacts=$_R ==="
        grep -E "^\[V0\]|^\[P[0-9]\]|^VERDICT" \
            /cluster/data/users/yjy/FlowSpec/logs/task2_"${SLURM_JOB_ID}".out \
            | tail -20 || true ;;
    task25z45)
        # Phase VII Task 25z45: P-arm divergence probe (§10.84 pre-reg).
        # 25z44's paired-round hybrid arms all produced 95971002c9207dc0
        # instead of golden d83f056284da2262 (12 prefill/VLM pw kernels
        # lose their atoc hook; all table-served surfaces identical).
        # Single process, 6 arms (H1/H2 hybrid, B1 base, H3 hybrid-after-
        # base, H4 after reset_cudagraph_trees, H5 after
        # clear_cublass_cache+base) discriminate the contamination
        # vector: cudagraph-tree replay vs cuBLAS workspace vs residual.
        # Also the SERVING test: H2 (hybrid#2, no base in between) —
        # golden => hybrid self-idempotent (multi-request safe).
        # No timing; obs A only; B=2; EXHAUSTIVE; private fresh dir.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z45_${TASK25Z45_TAG:-t25z45}_$$
        mkdir -p "$_R"
        export FLOWSPEC_PIN_CACHE_BASE="$_R"
        export FLOWSPEC_BATCH=2
        echo "=== task25z45 probe; artifact dir $_R ==="
        rc=0
        ( python benchmarks/task25z45_probe.py --tag "t25z45" ) || rc=$?
        echo "=== task25z45 rc=$rc; artifacts=$_R ==="
        grep -E "^\[H[0-9]|^\[B[0-9]|^VERDICT|reset_cudagraph|clear_cublass" \
            /cluster/data/users/yjy/FlowSpec/logs/task2_"${SLURM_JOB_ID}".out \
            | tail -20 || true ;;
    task25z46)
        # Phase VII Task 25z46: B=2 paired perf capstone RERUN with the
        # 25z45-probe fix (§10.85): AutotunePin.install() now deletes all
        # *.best_config from the active inductor cache dir (pin/capture
        # modes) — the probe proved the base arm's 27 .best_config writes
        # are the contamination vector (worker decoration-time read
        # bypasses the parent atoc for the 12 shared prefill/VLM pw
        # kernels => 9597 drift in every paired-round hybrid arm).
        # Identical protocol to 25z44: EXH+H1 table vs reduce-overhead,
        # 5 rotated paired rounds, win rule median(hybrid-base) p50 diff
        # <= -0.3ms AND V_OK (golden d83f056284da2262, never-relaxed
        # gate). EXPECTED: V golden + ALL 5 P-hybrid arms hashA == golden
        # (the fix's direct evidence; the log should carry
        # "[autotune_pin] neutralized 27 .best_config file(s)" at the
        # first post-base hybrid install) + ROBUST_ADOPTED => table
        # re-stamped with golden-bitstream perf => final B=2 deliverable
        # confirmation.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        _R=/cluster/data/users/yjy/FlowSpec/artifacts/task25z46_${TASK25Z46_TAG:-t25z46}_$$
        mkdir -p "$_R"
        export FLOWSPEC_PIN_CACHE_BASE="$_R"
        export FLOWSPEC_BATCH=2
        echo "=== task25z46 B=2 paired perf rerun (25z45 fix); artifact dir $_R ==="
        rc=0
        ( python benchmarks/task25z28_capstone.py \
            --table results/autotune_pin_b2_t25z38_exh_h1.json \
            --ref-hash d83f056284da2262 \
            --policy exh_h1_constraint --workload B=2 \
            --tag "t25z46" --replays 1 --rounds 5 --forensics \
            --kill-local-cache false ) || rc=$?
        echo "=== task25z46 rc=$rc; artifacts=$_R ==="
        grep -E "^\[V0\]|^\[P[0-9]\]|^VERDICT|neutralized" \
            /cluster/data/users/yjy/FlowSpec/logs/task2_"${SLURM_JOB_ID}".out \
            | tail -30 || true ;;
    task25e)
        # Phase VI Task 25e: structure-drift vs runtime-state arbitration for
        # the MA execution jitter (25d: intra-install stable, base stable,
        # MA+pin jitter; 25d x2/x4 were invalid isolations — fixed IR-path
        # whitelist). y1 control + code-cache set diff, y2 TRUE no-cudagraphs
        # MA, y3 TRITON-only gemm backends (runtime config patch).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25e_structure_probe.py \
            --phases "${TASK25E_PHASES:-y1,y2,y3}" \
            --table "${TASK25E_TABLE:-results/autotune_pin_denoise_t25c.json}" \
            --iters "${TASK25E_ITERS:-10}" --warmup "${TASK25E_WARMUP:-3}" \
            --tag "${TASK25E_TAG:-t25e}" $TASK25E_EXTRA ;;
    task25d)
        # Phase VI Task 25d: execution-level numerics jitter bisection under
        # FULLY pinned selection (25c phase C: one fingerprint, rebmk=0, but
        # 5/5 distinct bit hashes). Phases x0..x4 bisect intra-install vs
        # cross-install, cudagraph, cuBLAS choice, eager passes; run a
        # second job with CUBLAS_WORKSPACE_CONFIG set for the x5 arm.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        python benchmarks/task25d_jitter_probe.py \
            --phases "${TASK25D_PHASES:-xb,xb2,x0,x1,x2,x3,x4}" \
            --table "${TASK25D_TABLE:-results/autotune_pin_denoise_t25c.json}" \
            --iters "${TASK25D_ITERS:-10}" --warmup "${TASK25D_WARMUP:-3}" \
            --tag "${TASK25D_TAG:-t25d}" $TASK25D_EXTRA ;;
    task25z48)
        # Phase VIII §1 Task 25z48: B=1 TIMING-MODE attribution probe for
        # the t25z47 bimodal anomaly (identical bitstream 32.9 vs 19.2ms,
        # §10.88). 6 alternating H/B arms, per-arm: p50/p95 + full iter
        # list, cudagraph_skips counter delta, skip-reason capture (patched
        # cudagraph_trees skip logger), check_invariants status census,
        # run_eager call count, num_rerecord delta (silent per-iter
        # re-record below the 128 limit), nvidia-smi clocks, memory.
        # Pre-registered verdict map in §10.88 + probe docstring.
        # FLOWSPEC_PIN_CACHE_BASE set at submit (artifact dir).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        python benchmarks/task25z48_probe.py \
            --tag "${TASK25Z48_TAG:-t25z48}" \
            --table "${TASK25Z48_TABLE:-results/autotune_pin_denoise_t25z26_hybrid.json}" \
            --iters "${TASK25Z48_ITERS:-30}" \
            --warmup "${TASK25Z48_WARMUP:-5}" ;;
    task26_methods)
        # Phase VIII §5: the 11-method comparison (eval on GPU; the prompt
        # phase runs on the login node). EXHAUSTIVE + FX_GRAPH_CACHE=0
        # required for the best_manual pin table (kept EXHAUSTIVE winners).
        hostname
        nvidia-smi --query-gpu=name,uuid --format=csv,noheader
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        python benchmarks/task26_p8_methods.py \
            --phase eval --batch "${TASK26_BATCH:-1}" \
            --iters "${TASK26_ITERS:-30}" --warmup "${TASK26_WARMUP:-5}" \
            --random-k "${TASK26_RANDOM_K:-8}" \
            --budget-k "${TASK26_BUDGET_K:-4}" \
            --out "${TASK26_OUT:-}" ;;
    task3_context_profile)
        # Phase VIII §3 (§10.93): GPU-side gather_context — REAL
        # Graph/Region/Kernel profiling of the CURRENT best system
        # (pinned_best vs baseline_ro) -> results/task3_context_profile_
        # <tag>.json, consumed offline by ai_strategy.profile_context_info
        # into build_context['profile']. EXHAUSTIVE required (pinned arm
        # keeps EXHAUSTIVE triton winners; default space -> pin miss).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task3_context_profile_${TASK3CP_TAG:-t3c}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task3_context_profile.py \
            --tag "${TASK3CP_TAG:-t3c}" \
            --table "${TASK3CP_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --batch "${TASK3CP_BATCH:-1}" \
            --iters "${TASK3CP_ITERS:-30}" \
            --warmup "${TASK3CP_WARMUP:-5}" ;;
    task27_embed)
        # Phase VIII §4 probe: embed_prefix sub-attribution (vision tower
        # vs lang/state embeds vs eager-assembly residual) under the
        # CURRENT installed B=1/B=2 system. EXHAUSTIVE required (pin).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task27_embed_${TASK27_TAG:-t27}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task27_embed_breakdown.py \
            --tag "${TASK27_TAG:-t27}" \
            --table "${TASK27_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --batch "${TASK27_BATCH:-1}" \
            --iters "${TASK27_ITERS:-30}" \
            --warmup "${TASK27_WARMUP:-5}" ;;
    task28_vision)
        # §4 probe 2: kernel breakdown INSIDE the batched vision-tower
        # embed call (pin-coverage extension decision input).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task28_vision_${TASK28_TAG:-t28}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task28_vision_probe.py \
            --table "${TASK28_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --tag "${TASK28_TAG:-t28}" \
            --batch "${TASK28_BATCH:-1}" \
            --calls "${TASK28_CALLS:-5}" ;;
    task29_vision_ma)
        # §4 task29: paired vision-region max-autotune test (new scope
        # cg_consolidated_ma). EXHAUSTIVE + private fresh cache (pinned
        # denoise arms in BOTH arms; harness does NOT install — §10.98).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task29_${TASK29_TAG:-t29}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task29_vision_ma.py \
            --batch "${TASK29_BATCH:-1}" \
            --table "${TASK29_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --rounds "${TASK29_ROUNDS:-5}" \
            --iters "${TASK29_ITERS:-30}" --warmup "${TASK29_WARMUP:-5}" \
            --tag "${TASK29_TAG:-t29}" ;;
    task30_vision_pin)
        # §4 task30: deterministic vision-slot pin capture/replay on top
        # of the FROZEN t25z33 denoise table (capture serves denoise hits,
        # records only new vision slots; build_table merges). EXHAUSTIVE
        # required (vision autotune space + denoise candidate supersets).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task30_${TASK30_TAG:-t30}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task30_vision_pin.py \
            --base-table "${TASK30_BASE_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --batch "${TASK30_BATCH:-1}" \
            --envelope-src "${TASK30_ENV_SRC:-results/task25c_pin_probe_t25c.json}" \
            --envelope-path "${TASK30_ENV_PATH:-phases.A0_base.obs_max_abs}" \
            --attempts "${TASK30_ATTEMPTS:-3}" \
            --tag "${TASK30_TAG:-t30}" ;;
    task33_prefill_pin)
        # §4 task33 (§10.107 line A, conditional on task32 POTENTIAL):
        # deterministic prefill-backbone slot pin capture/replay on the
        # frozen vision table (task30 recipe extended to prefill slots).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task33_${TASK33_TAG:-t33}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task33_prefill_pin.py \
            --base-table "${TASK33_BASE_TABLE:-results/autotune_pin_vision_ma_t30b1.json}" \
            --prefill-mode "${TASK33_PREFILL_MODE:-max-autotune}" \
            --batch "${TASK33_BATCH:-1}" \
            --envelope-src "${TASK33_ENV_SRC:-results/task25c_pin_probe_t25c.json}" \
            --envelope-path "${TASK33_ENV_PATH:-phases.A0_base.obs_max_abs}" \
            --attempts "${TASK33_ATTEMPTS:-3}" \
            --tag "${TASK33_TAG:-t33}" ;;
    task32_prefill_ma)
        # §4 task32 (§10.107 line A): prefill VLM backbone max-autotune
        # probe — cur (reduce-overhead) vs pma (max-autotune), both on
        # the t30b1-class table (denoise+vision pinned; prefill backbone
        # misses -> EXHAUSTIVE passthrough, stochastic by design).
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task32_${TASK32_TAG:-t32}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task32_prefill_ma.py \
            --batch "${TASK32_BATCH:-1}" \
            --table "${TASK32_TABLE:-results/autotune_pin_vision_ma_t30b1.json}" \
            --rounds "${TASK32_ROUNDS:-5}" \
            --iters "${TASK32_ITERS:-30}" --warmup "${TASK32_WARMUP:-5}" \
            --tag "${TASK32_TAG:-t32}" ;;
    task31_vision_pin_pair)
        # §4 task31: IN-JOB paired confirmation of the task30 table
        # (cur = t25z33 + cg_consolidated vs mapin = t30b1 +
        # cg_consolidated_ma). No EXHAUSTIVE autotune needed at runtime
        # (both arms replay pinned tables) but keep the env for cache
        # hygiene; private fresh cache per §robustness protocol.
        export TORCHINDUCTOR_FX_GRAPH_CACHE=0
        export TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_SEARCH_SPACE=EXHAUSTIVE
        export FLOWSPEC_PIN_CACHE_BASE="${FLOWSPEC_PIN_CACHE_BASE:-/cluster/data/users/yjy/FlowSpec/artifacts/task31_${TASK31_TAG:-t31}_$$}"
        mkdir -p "$FLOWSPEC_PIN_CACHE_BASE"
        python benchmarks/task31_vision_pin_pair.py \
            --batch "${TASK31_BATCH:-1}" \
            --cur-table "${TASK31_CUR_TABLE:-results/autotune_pin_denoise_t25z33_realloc.json}" \
            --pin-table "${TASK31_PIN_TABLE:-results/autotune_pin_vision_ma_t30b1.json}" \
            --envelope-src "${TASK31_ENV_SRC:-results/task25c_pin_probe_t25c.json}" \
            --envelope-path "${TASK31_ENV_PATH:-phases.A0_base.obs_max_abs}" \
            --pin-prefill-mode "${TASK31_PIN_PREFILL_MODE:-reduce-overhead}" \
            --cur-vision-mode "${TASK31_CUR_VISION_MODE:-cg_consolidated}" \
            --adopt-threshold "${TASK31_ADOPT_THRESHOLD:--0.5}" \
            --rounds "${TASK31_ROUNDS:-5}" \
            --iters "${TASK31_ITERS:-30}" --warmup "${TASK31_WARMUP:-5}" \
            --tag "${TASK31_TAG:-t31}" ;;
    accept|diag|micro|paired|task3|task4|task5|task6|task6pass|task7)
        # TASK7_VISION (if set in the submit environment) is read directly from
        # os.environ by the task7 phase; no CLI plumbing needed.
        python benchmarks/task2_kernel_schedule.py --phase "$PHASE" \
            --seeds "$SEEDS" --iters 15 --warmup 3 --tag "$TAG" \
            --rounds "${TASK2_ROUNDS:-3}" \
            --plans-dir "${TASK2_PLANS_DIR:-configs/task2_plans}" ;;
    *)
        python benchmarks/task2_kernel_schedule.py --phase context ;;
esac