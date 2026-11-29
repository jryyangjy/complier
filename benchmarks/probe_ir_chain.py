"""Probe: export denoise_step (static cache) and dump the node chain feeding one
cross-layer expert k_proj, to design the IR-level constant-substitution pass."""
import os, sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
g = torch.Generator().manual_seed(0); dev = "cuda"
from run_smolvla import build_batch
from ai_compiler.passes.static_cache import install_static_cache
from ai_compiler.passes.kv_hoisting import _vlm, _cross_layer_indices
from lerobot.policies.smolvla import SmolVLAPolicy
policy = SmolVLAPolicy.from_pretrained(os.environ.get("FLOWSPEC_CHECKPOINTS","/cluster/data/users/yjy/FlowSpec/checkpoints")+"/smolvla_base").to(dev).eval()
model = policy.model
_si,_u = install_static_cache(policy.config.num_vlm_layers)
orig = model.denoise_step
cap={}
def hook(prefix_pad_masks,past_key_values,x_t,timestep):
    cap.setdefault("pfx",prefix_pad_masks.detach()); cap.setdefault("pkv",past_key_values); cap.setdefault("x",x_t.detach().clone()); cap.setdefault("t",timestep.detach().clone())
    return orig(prefix_pad_masks,past_key_values,x_t,timestep)
model.denoise_step=hook
b,n=build_batch(policy,dev,g)
with torch.no_grad(): policy.predict_action_chunk(b,noise=n)
model.denoise_step=orig

class _Step(torch.nn.Module):
    def __init__(self):
        super().__init__(); self._model=model; self._pfx_pad=cap["pfx"]; self._pkv=cap["pkv"]
    def forward(self, x_t, timestep):
        return self._model.denoise_step(self._pfx_pad, self._pkv, x_t, timestep)
step=_Step()
ep = torch.export.export(step, (cap["x"], cap["t"]), strict=False)
gm = ep.module()
# dump get_attr names (weight constants) and trace cross-layer k/v_proj linears
vlm2=_vlm(model)
ga=[nd for nd in gm.graph.nodes if nd.op=="get_attr"]
def names(pat): return [nd for nd in ga if pat in nd.target]
k1=names("lm_expert.layers.1.self_attn.k_proj.weight")
v1=names("lm_expert.layers.1.self_attn.v_proj.weight")
print("cross li=1 k_proj.weight get_attr:", [n.target for n in k1])
print("cross li=1 v_proj.weight get_attr:", [n.target for n in v1])
def dump_chain(wnode, label):
    users=list(wnode.users)
    print(f"  {label} weight users:", [(u.name, str(u.target).split('.')[-1]) for u in users])
    if not users: return
    L=users[0]
    print(f"  {label} LINEAR:", L.name, str(L.target).split('.')[-1], "nargs", len(L.args))
    for i,a in enumerate(L.args):
        desc = (a.name, str(a.target).split('.')[-1] if hasattr(a,'target') else type(a).__name__) if hasattr(a,'name') or hasattr(a,'target') else repr(a)[:40]
        print(f"     arg{i}:", desc)
    inp=L.args[0]
    chain=[]
    while hasattr(inp,"name"):
        chain.append((inp.name, (str(inp.target).split('.')[-1] if hasattr(inp,'target') else inp.op)))
        if inp.op in ("placeholder","get_attr") or not inp.args: break
        inp=inp.args[0]
    print(f"  {label} input chain leaf->linear:", chain[::-1])
    print(f"  {label} linear users:", [(x.name, str(x.target).split('.')[-1], (x.meta.get('shape') if hasattr(x,'meta') else None)) for x in L.users])
if k1: dump_chain(k1[0], "k_proj")
if v1: dump_chain(v1[0], "v_proj")
