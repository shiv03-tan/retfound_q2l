"""Save supervised ImageNet-21k ViT-L/16 weights in the same format as the
MAE checkpoints, so train.py can load them with --backbone-weights.

Run once from C:\\Research\\retfound_q2l (needs internet, about 1.2 GB):
    python make_in21k_weights.py

Output: weights\\vit_large_in21k.pth   ({"model": state_dict}, classifier head removed)
"""
from pathlib import Path
import torch
import timm

TAG = "vit_large_patch16_224.augreg_in21k"   # supervised ImageNet-21k, 224 px, patch 16
out = Path("weights") / "vit_large_in21k.pth"
out.parent.mkdir(exist_ok=True)

model = timm.create_model(TAG, pretrained=True, num_classes=0)
sd = {k: v for k, v in model.state_dict().items() if not k.startswith("head")}
torch.save({"model": sd}, out)

print("saved", out, "with", len(sd), "tensors")
for k in ("cls_token", "pos_embed", "patch_embed.proj.weight", "blocks.23.mlp.fc2.weight", "norm.weight"):
    print(f"  {k:28s} {tuple(sd[k].shape) if k in sd else 'MISSING'}")

# Compare key names with the RETFound checkpoint if it is found nearby
for cand in Path(".").rglob("RETFound_mae_meh.pth"):
    ref = torch.load(cand, map_location="cpu", weights_only=False)
    ref = ref.get("model", ref)
    ref_keys = {k for k in ref if not k.startswith(("head", "decoder", "mask_token"))}
    print("keys in RETFound but not here:", sorted(ref_keys - set(sd))[:10])
    print("keys here but not in RETFound:", sorted(set(sd) - ref_keys)[:10])
    break
