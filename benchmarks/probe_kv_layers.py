import os, sys
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import torch
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
from run_smolvla import build_batch
from ai_compiler.passes.static_cache import install_static_cache
dev="cuda"
from lerobot.policies.smolvla import SmolVLAPolicy
policy = SmolVLAPolicy.from_pretrained(os.environ.get("FLOWSPEC_CHECKPOINTS","/cluster/data/users/yjy/FlowSpec/checkpoints")+"/smolvla_base").to(dev).eval()
model = policy.model; vlm = model.vlm_with_expert
print("num_vlm_layers", vlm.num_vlm_layers, "num_expert_layers", vlm.num_expert_layers,
      "self_attn_every_n_layers", vlm.self_attn_every_n_layers, "attention_mode", vlm.attention_mode)
models=[vlm.get_vlm_model().text_model, vlm.lm_expert]
ml=vlm.get_model_layers(models)
print("n_expert_layers in lm_expert:", len(vlm.lm_expert.layers))
g=torch.Generator().manual_seed(0)
_install,_u=install_static_cache(policy.config.num_vlm_layers)
orig=model.denoise_step
cap={}
def hook(prefix_pad_masks,past_key_values,x_t,timestep):
    cap.setdefault("pkv",past_key_values); return orig(prefix_pad_masks,past_key_values,x_t,timestep)
model.denoise_step=hook
b,n=build_batch(policy,dev,g)
with torch.inference_mode(): policy.predict_action_chunk(b,noise=n)
model.denoise_step=orig
pkv=cap["pkv"]
print("layer  cross?  expert?  kproj_in  vproj_in  prefixK(B,H,S,D)  flatten")
for li in range(len(ml[1])):
    cross = not (li % vlm.self_attn_every_n_layers == 0)
    el = ml[1][li]
    kin = el.self_attn.k_proj.in_features if el is not None else None
    vin = el.self_attn.v_proj.in_features if el is not None else None
    K = pkv.layers[li].keys  # [B, H, S, D]
    hd = K.shape[1]*K.shape[3]  # H*D = flattened projection input dim
    print(f"li={li:2d} cross={cross!s:5s} expert={el is not None!s:5s} "
          f"kproj_in={kin} vproj_in={vin} prefixK={tuple(K.shape)} H*D={hd}")
