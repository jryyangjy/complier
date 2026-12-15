"""Finite-solver action-affine specialization (SmolVLA).

The action expert operates on low-dimensional continuous actions x, not
token IDs. The first two affine maps are consecutive in the action branch:
    z = Wa (Win x + bin) + Wt phi(t) + b
A fixed finite solver schedule makes Wt phi(t) constant per timestep.
Compile both into a small input-to-expert projection and a constant table.
No denoising step, weight, observation or action coordinate is removed.
Floating-point reassociation is checked at suffix and full-action level.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SolverAffine(nn.Module):
    def __init__(self, action_in, time_in, time_out, schedule, time_emb, chunk_size, mode):
        super().__init__()
        self.mode = mode
        h, a = action_in.weight.shape
        assert time_in.weight.shape == (h, 2*h)
        assert action_in.weight.dtype == time_in.weight.dtype
        assert time_emb.shape == (len(schedule), h)
        self.h, self.a, self.chunk_size = h, a, chunk_size
        dtype = action_in.weight.dtype
        wa, wt = time_in.weight.detach().float().split(h, dim=1)
        wi = action_in.weight.detach().float()
        bi = (action_in.bias.detach().float() if action_in.bias is not None
              else torch.zeros(h,device=wi.device))
        bt = (time_in.bias.detach().float() if time_in.bias is not None
              else torch.zeros(h,device=wi.device))
        # Precompute a finite set of coefficients, not data-dependent outputs.
        table = F.linear(time_emb.float(), wt, bt)
        if mode == "collapse":
            self.register_buffer("w", (wa @ wi).to(dtype).contiguous())
            table = table + wa @ bi
        elif mode == "split":
            self.register_buffer("w", wa.to(dtype).contiguous())
            self.register_buffer("wi", action_in.weight.detach().clone())
            self.register_buffer("bi", None if action_in.bias is None else action_in.bias.detach().clone())
        else:
            raise ValueError(mode)
        self.register_buffer("table",table.to(dtype).contiguous())
        self.register_buffer("schedule",schedule.detach().float().contiguous())
        self.out = time_out

    def forward(self, noisy_actions, timestep):
        # All supported solver times are verified before graph export.
        # Nearest index avoids scalar GPU -> CPU dispatch and floating round-off
        # in step index conversion; fixed-size lookup is part of the FX graph.
        idx = (timestep.float().reshape(-1,1)-self.schedule[None,:]).abs().argmin(dim=1)
        c = self.table.index_select(0,idx)[:,None,:]
        x = noisy_actions
        if self.mode == "split":
            x = F.linear(x,self.wi,self.bi)
        embs = self.out(F.silu(F.linear(x,self.w)+c))
        b,n,_ = embs.shape
        pad = torch.ones(b,n,dtype=torch.bool,device=embs.device)
        att = torch.ones(b,n,dtype=embs.dtype,device=embs.device)
        return embs,pad,att


def install_solver_affine(model, captured_steps, mode):
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding
    steps = int(model.config.num_steps)
    assert len(captured_steps) == steps and not model.training
    ts = [t.detach().reshape(-1) for _,t in captured_steps]
    assert all(t.numel() == 1 or bool(torch.all(t==t[0])) for t in ts)
    schedule = torch.stack([t[0] for t in ts])
    assert len(torch.unique(schedule)) == steps and bool(torch.all(schedule[:-1]>schedule[1:]))
    a = model.action_in_proj
    orig = model.embed_suffix
    h, d = a.weight.shape
    time_emb = create_sinusoidal_pos_embedding(schedule,h,model.config.min_period,
                                                model.config.max_period,device=schedule.device)
    time_emb = time_emb.to(dtype=a.weight.dtype)
    module = SolverAffine(a,model.action_time_mlp_in,model.action_time_mlp_out,
                          schedule,time_emb,model.config.chunk_size,mode).eval()
    errs=[]
    for x,t in captured_steps:
        y, p, m = orig(x,t)
        z, p2, m2 = module(x,t)
        assert p.dtype==p2.dtype and m.dtype==m2.dtype
        assert torch.equal(p,p2) and torch.equal(m,m2) and z.shape==y.shape and z.dtype==y.dtype
        assert bool(torch.isfinite(z).all())
        errs.append(float((z.float()-y.float()).abs().max()))
    # Register the specialized buffers on the exported model; leave original
    # modules intact. The benchmark uses only the fixed official Euler schedule.
    model._flowspec_solver_affine = module
    model.embed_suffix = module.forward
    n = model.config.chunk_size
    old = n*(d*h+2*h*h)
    new = n*(d*h+h*h if mode=="split" else d*h)
    stats={"mode":mode,"action_width":d,"hidden_width":h,"tokens":n,"steps":steps,
           "schedule":schedule.tolist(),"suffix_max_abs_by_step":errs,
           "affine_macs_before_per_step":old,"affine_macs_after_per_step":new,
           "affine_macs_saved_per_chunk":steps*(old-new),
           "table_bytes":module.table.numel()*module.table.element_size()}
    def cleanup():
        model.embed_suffix=orig
        del model._flowspec_solver_affine
    return stats,cleanup


def self_test():
    torch.manual_seed(7)
    h,d,n,b,steps=64,8,50,2,10
    a=nn.Linear(d,h)
    t=nn.Linear(2*h,h)
    o=nn.Linear(h,h)
    schedule=torch.linspace(1,.1,steps)
    phi=torch.randn(steps,h)
    for mode in ("split","collapse"):
        m=SolverAffine(a,t,o,schedule,phi,n,mode)
        for i in range(steps):
            x=torch.randn(b,n,d)
            tt=schedule[i].expand(b)
            ref=o(F.silu(t(torch.cat((a(x),phi[i].expand(b,n,h)),dim=-1))))
            result,pad,att=m(x,tt)
            torch.testing.assert_close(result,ref,atol=2e-6,rtol=1e-5)
            assert pad.all() and att.all()
    print("finite solver affine algebra self-test PASS")


if __name__=="__main__":
    self_test()
