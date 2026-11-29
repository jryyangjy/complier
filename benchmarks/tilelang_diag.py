#!/usr/bin/env python
"""FlowSpec P4 diagnostic: WHY does TileLang GEMM fail on sm_120? Isolate:
   (1) does ANY TileLang kernel (trivial add) compile on this arch?
   (2) full traceback of the GEMM (mma) compile error.
   (3) what target/arch does TileLang detect?"""
import sys, traceback, torch
def main():
    print("device", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0), flush=True)
    import tilelang
    from tilelang import language as T
    print("tilelang", tilelang.__version__, flush=True)
    try:
        from tilelang import __version__ as v
        import tilelang.env as env
        for attr in dir(tilelang):
            if 'target' in attr.lower() or 'arch' in attr.lower():
                print("tilelang.", attr, flush=True)
    except Exception as e:
        print("env introspect err", e, flush=True)

    # (1) trivial elementwise add
    print("=== trivial add kernel ===", flush=True)
    try:
        @tilelang.jit
        def add(A: T.Tensor((1024,), "float32"), B: T.Tensor((1024,), "float32")):
            C = T.empty((1024,), "float32")
            with T.Kernel(1024 // 256) as bx:
                for i in T.serial(256):
                    C[bx * 256 + i] = A[bx * 256 + i] + B[bx * 256 + i]
            return C
        a = torch.randn(1024, device="cuda"); b = torch.randn(1024, device="cuda")
        c = add(a, b); torch.cuda.synchronize()
        print("ADD OK, max diff", float((c - (a + b)).abs().max()), flush=True)
    except Exception:
        print("ADD FAILED:\n", traceback.format_exc(), flush=True)

    # (2) GEMM full traceback
    print("=== GEMM (mma) kernel ===", flush=True)
    M, N, K = 50, 2048, 720
    try:
        @tilelang.jit
        def matmul(A: T.Tensor((M, K), "bfloat16"), B: T.Tensor((K, N), "bfloat16")):
            C = T.empty((M, N), "bfloat16")
            with T.Kernel(T.ceildiv(N, 128), T.ceildiv(M, 128), threads=256) as (bx, by):
                accum = T.alloc_fragment((128, 128), "float32")
                T.clear(accum)
                for ko in T.Pipelined(T.ceildiv(K, 32), num_stages=2):
                    A_f = T.alloc_fragment((128, 32), "bfloat16")
                    B_f = T.alloc_fragment((32, 128), "bfloat16")
                    T.copy(A[by * 128, ko * 32], A_f)
                    T.copy(B[ko * 32, bx * 128], B_f)
                    T.gemm(A_f, B_f, accum)
                T.copy(accum, C[by * 128, bx * 128])
            return C
        a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
        c = matmul(a, b); torch.cuda.synchronize()
        print("GEMM OK, max diff", float((c.float() - (a.float() @ b.float())).abs().max()), flush=True)
    except Exception:
        print("GEMM FAILED (full traceback):\n", traceback.format_exc(), flush=True)

if __name__ == "__main__":
    main()
