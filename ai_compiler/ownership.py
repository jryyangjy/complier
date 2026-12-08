"""Phase VI Task 7: explicit cross-region boundary-ownership policy.

Task 4 (§10.10) discovered and Task 4b (§10.11) fixed the first instance: a
tensor PRODUCED inside a CUDA-graph-captured region becomes a cudagraph static
buffer; consuming it as an input of ANOTHER captured region trips
cudagraph_trees' "accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run" safety check. The Task 4b fix — clone the
tensor EAGERLY, outside the capture, so the consumer receives an ordinary
tensor — was gated IMPLICITLY on the compile mode
(`clone_kv = mode in ("reduce-overhead", "max-autotune")`).

This module makes the policy explicit and observable. Every tensor that crosses
a compilation-region boundary is registered with:
  * what crosses (tensor identity),
  * the producer and consumer regions,
  * the copy policy chosen (and why — the failure mode it avoids),
  * runtime statistics recorded lazily on first clone: copy count, bytes copied
    per request (the D2D traffic the policy adds), and shape/dtype (lifecycle
    evidence: which allocations are the boundary tensors).

The registry is pure-stdlib (JSON-native) so it works on the login node; the
compiler populates it at install time and the router updates it per request.
"""
from __future__ import annotations
from dataclasses import dataclass, field

# Supported boundary policies:
#   none                  — boundary tensor consumed without protection; only
#                           safe when the consumer region is not captured or the
#                           producer is eager.
#   clone_outside_capture — producer region is CG-captured; clone the tensor
#                           eagerly OUTSIDE the capture so consumers see ordinary
#                           tensors. Costs one D2D copy per request per boundary
#                           tensor (bytes recorded at runtime). Proven by Task 4b.
#   mark_step_begin       — alternative suggested by cudagraph_trees' error text
#                           (torch.compiler.cudagraph_mark_step_begin per
#                           invocation); NOT implemented here, listed for the
#                           AI's plan space.
POLICIES = ("none", "clone_outside_capture", "mark_step_begin")


@dataclass
class BoundaryEntry:
    tensor: str            # what crosses the boundary (e.g. StaticCache KV)
    producer: str          # region that produces it (e.g. prefill_region_cudagraph)
    consumer: str          # region that consumes it (e.g. denoise_region_cudagraph)
    policy: str            # one of POLICIES
    why: str               # failure mode the policy avoids
    copies: int = 0                 # runtime: clones performed (cumulative)
    bytes_per_request: int = 0      # runtime: D2D bytes copied per request
    shape_dtype: str = ""           # runtime: recorded on first clone


@dataclass
class OwnershipRegistry:
    """JSON-native registry of cross-region boundary tensors."""
    entries: list = field(default_factory=list)

    def register(self, tensor: str, producer: str, consumer: str,
                 policy: str, why: str) -> dict:
        if policy not in POLICIES:
            raise ValueError(f"unknown boundary policy {policy!r} (want {POLICIES})")
        e = {"tensor": tensor, "producer": producer, "consumer": consumer,
             "policy": policy, "why": why,
             "copies": 0, "bytes_per_request": 0, "shape_dtype": ""}
        self.entries.append(e)
        return e

    def record_clone(self, entry: dict, tensors) -> None:
        """Update runtime stats after an eager boundary clone. `tensors` is the
        list of cloned tensors (all boundary tensors of one request)."""
        n = len(tensors)
        entry["copies"] += 1
        entry["bytes_per_request"] = sum(t.numel() * t.element_size()
                                         for t in tensors)
        if n:
            t0 = tensors[0]
            head = f"{tuple(t0.shape)}:{str(t0.dtype).replace('torch.', '')}"
            entry["shape_dtype"] = head if n <= 2 else f"{n} tensors, first {head}"

    def to_dict(self):
        return {"policies": list(POLICIES),
                "entries": [dict(e) for e in self.entries]}


__all__ = ["POLICIES", "BoundaryEntry", "OwnershipRegistry"]