"""Finite-horizon velocity reuse lowering for fixed-step flow VLA.

Reference adaptation of ICML 2026 DP-Cache: reuse the last computed result
inside a fixed middle window. FlowSpec extension: compile a per-step choice
of exact evaluation, hold, or first-order velocity extrapolation, calibrated
against final action error. No cross-request cache, no model training.

This is approximate program specialization. All original Euler update steps
remain; only selected expert evaluations are replaced.
"""
from __future__ import annotations


class SolverReuse:
    def __init__(self, model, steps):
        self.model = model
        self.steps = steps
        self.raw = model.denoise_step
        self.schedule = {}
        self.index = 0
        self.history = []
        self.calls = 0

    def reset(self, schedule):
        self.schedule = {int(k): v for k, v in schedule.items()}
        assert all(1 <= k < self.steps - 1 and v in ("hold", "linear")
                   for k, v in self.schedule.items())
        self.index = self.calls = 0
        self.history = []

    def install(self):
        def step(prefix_pad_masks, past_key_values, x_t, timestep):
            i = self.index
            self.index += 1
            assert i < self.steps
            mode = self.schedule.get(i)
            if mode is None:
                out = self.raw(prefix_pad_masks, past_key_values, x_t, timestep)
                self.calls += 1
                if self.schedule:
                    # Copy outside CUDA Graph: subsequent evaluations may
                    # overwrite captured output storage. Keep at most 2.
                    self.history.append((i, out.clone()))
                    self.history = self.history[-2:]
                return out
            assert self.history, "first step must be evaluated"
            j, vj = self.history[-1]
            if mode == "hold":
                return vj
            assert len(self.history) == 2, "linear reuse requires two actual evaluations"
            k, vk = self.history[0]
            # Official Euler grid is uniformly spaced. Interpolation coefficient
            # is a compile-time scalar derived from the schedule's step indices.
            return vj + ((i-j)/(j-k))*(vj-vk)
        self.model.denoise_step = step

    def finish(self):
        assert self.index == self.steps
        assert self.calls == self.steps-len(self.schedule)

    def uninstall(self):
        self.model.denoise_step = self.raw


def fixed_window(steps, period):
    """DP-Cache-inspired baseline: normalized middle 20%-80%, periodic refresh."""
    lo, hi = int(.2*steps), int(.8*steps)
    return {i:"hold" for i in range(lo,hi)
            if (i-lo)%period != 0}


def legal_schedule(schedule, steps):
    evaluated=0
    for i in range(steps):
        mode=schedule.get(i)
        if mode is None:
            evaluated+=1
        elif mode=="hold" and evaluated>=1:
            pass
        elif mode=="linear" and evaluated>=2:
            pass
        else:
            return False
    return 0 not in schedule and steps-1 not in schedule


def self_test():
    import torch
    from types import SimpleNamespace
    def step(p,kv,x,t):
        return x
    m=SimpleNamespace(denoise_step=step)
    r=SolverReuse(m,10);r.install()
    r.reset({2:"linear",4:"hold"})
    ys=[m.denoise_step(None,None,torch.tensor(float(i)),None) for i in range(10)]
    r.finish()
    assert ys[2].item()==2 and ys[4].item()==3 and r.calls==8
    r.uninstall()
    assert legal_schedule({2:"linear",4:"hold"},10)
    assert not legal_schedule({1:"linear"},10)
    print("solver reuse self-test PASS")


if __name__=="__main__":
    self_test()
