"""Add pooled-head single-modality baselines (CFP-only and UWF-only P0-type heads).

Run ONCE from C:\\Research\\retfound_q2l in the (mmrdr) environment, AFTER
patch_extra_experiments.py (already done):
    python patch_pooled_specialists.py

New experiment names:
  a_pool  CFP-only training, pooled linear head (same as P0's head)
          -> outputs/exp_a_cfp_pool_wm_s<seed>
  b_pool  UWF-only training, pooled linear head
          -> outputs/exp_b_uwf_pool_wm_s<seed>
Everything else (split, sampling, augmentation, checkpoint and threshold
selection) is exactly as in experiments A and B.
"""
import re
import shutil
import sys
from pathlib import Path

root = Path('.')
cfg_p = root / 'src' / 'config.py'
s = cfg_p.read_text(encoding='utf-8')
if '"_pool"' in s:
    sys.exit('Already patched.')
anchor = '    for suffix in ("_pad", "_imnet"):\n'
if s.count(anchor) != 1:
    sys.exit('src/config.py: run patch_extra_experiments.py first (anchor not found). Nothing changed.')
s = s.replace(anchor, '''    if experiment in ("a_pool", "b_pool"):
        cfg = _get_config_base(experiment[0], project_root)
        cfg.experiment = cfg.experiment + "_pool"
        cfg.head_type = "pooled_shared"
        cfg.description = cfg.description.replace("Q2L", "pooled linear head")
        return cfg
''' + anchor)
shutil.copyfile(cfg_p, str(cfg_p) + '.before_pool')
cfg_p.write_text(s, encoding='utf-8')

for name in ('train.py', 'save_predictions.py', 'fgadr_external_eval.py', 'measure_cost.py'):
    p = root / name
    if not p.is_file():
        continue
    t = p.read_text(encoding='utf-8')
    m = re.search(r'choices=\[([^\]]*"j5"[^\]]*)\]', t)
    if not m or '"a_pool"' in t:
        continue
    shutil.copyfile(p, str(p) + '.before_pool')
    p.write_text(t[:m.end(1)] + ', "a_pool", "b_pool"' + t[m.end(1):], encoding='utf-8')
    print(f'Extended --experiment choices in {name}')

sys.path.insert(0, str(root.resolve()))
from src.config import get_config  # noqa: E402
for e in ('a', 'a_pool', 'b_pool', 'p0'):
    c = get_config(e)
    print(f'  {e:7s} -> folder {c.experiment}, modalities={c.modalities}, head={c.head_type}')
print('Patch OK.')
