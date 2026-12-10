"""Allow CMQC (experiment d) with the ImageNet backbone and with padded images.

Run ONCE from C:\\Research\\retfound_q2l in the (mmrdr) environment:
    python patch_cmqc_variants.py
Adds the experiment names d_imnet and d_pad to the --experiment choices.
(src/config.py already handles the _imnet and _pad suffixes.)
"""
import re
import shutil
import sys
from pathlib import Path

root = Path('.')
for name in ('train.py', 'save_predictions.py', 'fgadr_external_eval.py', 'measure_cost.py'):
    p = root / name
    if not p.is_file():
        continue
    t = p.read_text(encoding='utf-8')
    if '"d_imnet"' in t:
        print(f'{name}: already patched')
        continue
    m = re.search(r'choices=\[([^\]]*"j5"[^\]]*)\]', t)
    if not m:
        continue
    shutil.copyfile(p, str(p) + '.before_cmqc')
    p.write_text(t[:m.end(1)] + ', "d_imnet", "d_pad"' + t[m.end(1):], encoding='utf-8')
    print(f'Extended --experiment choices in {name}')
sys.path.insert(0, str(root.resolve()))
from src.config import get_config  # noqa: E402
for e in ('d_imnet', 'd_pad'):
    c = get_config(e)
    print(f'  {e:8s} -> folder {c.experiment}, modality conditioning={c.use_modality_conditioning}, preprocess={c.preprocess}')
print('Patch OK.')
