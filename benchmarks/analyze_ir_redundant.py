"""FlowSpec Core Task 2 · Pass D analysis: quantify redundant copy/cast nodes in the
real exported denoise_step IR, and (optionally) their profiled GPU time, to decide
whether redundant copy/cast elimination is a meaningful lever."""
import os, sys
from collections import Counter
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
g = torch.Generator().manual_seed(0); dev = "cuda"
from run_smolvla import build_batch
from ai_compiler.passes.static_cache import install_static_cache
from lerobot.policies.smolvla import SmolVLAPolicy
policy = SmolVLAPolicy.from_pretrained(os.environ.get("FLOWSPEC_CHECKPOINTS","/cluster/data/users/yjy/FlowSpec/checkpoints")+"/smolvla_base").to(dev).eval()
model = policy.model
_si,_u = install_static_cache(policy.config.num_vlm_layers)
orig = model.denoise_step
cap = {}
def hook(prefix_pad_masks,past_key_values,x_t,timestep):
    cap.setdefault("pfx",prefix_pad_masks.detach()); cap.setdefault("pkv",past_key_values); cap.setdefault("x",x_t.detach().clone()); cap.setdefault("t",timestep.detach().clone())
    return orig(prefix_pad_masks,past_key_values,x_t,timestep)
model.denoise_step = hook
b,n = build_batch(policy,dev,g)
with torch.no_grad(): policy.predict_action_chunk(b,noise=n)
model.denoise_step = orig
class _Step(torch.nn.Module):
    def __init__(self):
        super().__init__(); self._model=model; self._pfx_pad=cap["pfx"]; self._pkv=cap["pkv"]
    def forward(self, x_t, timestep):
        return self._model.denoise_step(self._pfx_pad, self._pkv, x_t, timestep)
step=_Step()
ep = torch.export.export(step, (cap["x"], cap["t"]), strict=False)
gm = ep.module()
nodes = list(gm.graph.nodes)
print("total nodes:", len(nodes))
def opname(nd):
    s = str(nd.target).replace("torch.ops.","").replace("torch.","")
    return s
c = Counter(opname(nd) for nd in nodes if nd.op=="call_function")
print("top call_function aten ops:")
for k,v in c.most_common(30):
    print(f"  {v:5d}  {k}")
print("--- copy/cast/clone/contiguous/shape-ish (exact) ---")
tot=0
for k in sorted(c):
    if any(t in k for t in ["_to_copy","copy_","clone","contiguous","reshape","view","transpose","permute","squeeze","unsqueeze","expand","_to."]):
        print(f"  {c[k]:5d}  {k}"); tot+=c[k]
print("  subtotal shape/copy/cast nodes:", tot)
casts=[nd for nd in nodes if nd.op=="call_function" and "_to_copy" in opname(nd)]
print("n_to_copy_nodes:", len(casts))
dt=Counter()
for nd in casts:
    for a in nd.args:
        if isinstance(a, torch.dtype): dt[str(a)]+=1
print("to_copy target dtypes:", dict(dt))
