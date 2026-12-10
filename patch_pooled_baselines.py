"""Add the P0 and P1 baselines (RETFound + pooled linear head).

  P0: shared backbone -> mean-pooled tokens -> one linear head (7 logits)
  P1: shared backbone -> mean-pooled tokens -> one linear head per modality,
      selected by the known modality

Everything else is unchanged and matched to J0/J1/J5: backbone, fine-tuning,
learning rates (head uses the decoder LR, 1e-4), loss, balanced sampling,
within-modality mixing, early stopping and threshold selection.

Put pooled_head.py next to this script, then run from C:\\Research\\retfound_q2l:
  python patch_pooled_baselines.py
Train with, e.g.:
  python train.py --experiment p0 --mix-within-modality --train-seed 42 --project-root . --backbone-weights ... --num-workers 4
Backups: src/model.py.before_pooled_patch, src/config.py.before_pooled_patch
"""
import shutil
import sys
from pathlib import Path

mp, cp, hp = Path('src/model.py'), Path('src/config.py'), Path('pooled_head.py')
for p in (mp, cp, hp):
    if not p.is_file():
        sys.exit(f'{p} not found. Run from the retfound_q2l folder with pooled_head.py in it.')
m, c = mp.read_text(encoding='utf-8'), cp.read_text(encoding='utf-8')
if 'PooledLinearHead' in m:
    sys.exit('Already patched.')

m_edits = [
    ('from .q2l_decoder import Q2LDecoder\n',
     'from .q2l_decoder import Q2LDecoder\nfrom .pooled_head import PooledLinearHead\n'),
    ('            adaptive_query_mode=getattr(cfg, "adaptive_query_mode", "none"),\n        )\n',
     '            adaptive_query_mode=getattr(cfg, "adaptive_query_mode", "none"),\n        )\n'
     '        # P0/P1 baselines: replace the Q2L decoder with a pooled linear head\n'
     '        head_type = getattr(cfg, "head_type", "q2l")\n'
     '        if head_type in ("pooled_shared", "pooled_modality"):\n'
     '            self.decoder = PooledLinearHead(\n'
     '                d_model=cfg.d_model, num_labels=cfg.num_labels,\n'
     '                num_modalities=cfg.num_modalities,\n'
     '                per_modality=(head_type == "pooled_modality"),\n'
     '                dropout=cfg.dropout,\n'
     '            )\n'),
]
c_edits = [
    ('    adaptive_query_mode: str = "none"\n',
     '    adaptive_query_mode: str = "none"\n'
     '    # "q2l" (default) or "pooled_shared" (P0) / "pooled_modality" (P1)\n'
     '    head_type: str = "q2l"\n'),
    ('    elif experiment in ("j0", "j1", "j3", "j4", "j5"):\n',
     '    elif experiment in ("p0", "p1"):\n'
     '        head = {"p0": "pooled_shared", "p1": "pooled_modality"}[experiment]\n'
     '        return Config(\n'
     '            experiment=f"exp_{experiment}",\n'
     '            description=f"Baseline: RETFound + pooled linear head ({head}, {experiment.upper()})",\n'
     '            modalities=["cfp", "uwf"],\n'
     '            balanced_sampling=True,\n'
     '            use_modality_conditioning=False,\n'
     '            head_type=head,\n'
     '            project_root=project_root,\n'
     '        )\n'
     '    elif experiment in ("j0", "j1", "j3", "j4", "j5"):\n'),
    ('Choose from a/b/c/d/j0/j1/j3/j4/j5.', 'Choose from a/b/c/d/p0/p1/j0/j1/j3/j4/j5.'),
]
for text, edits, name in ((m, m_edits, 'src/model.py'), (c, c_edits, 'src/config.py')):
    for old, _ in edits:
        if text.count(old) != 1:
            sys.exit(f'Could not find this part of {name} exactly once; nothing changed:\n{old[:80]}')
for old, new in m_edits:
    m = m.replace(old, new)
for old, new in c_edits:
    c = c.replace(old, new)

shutil.copyfile(mp, 'src/model.py.before_pooled_patch')
shutil.copyfile(cp, 'src/config.py.before_pooled_patch')
shutil.copyfile(hp, 'src/pooled_head.py')
mp.write_text(m, encoding='utf-8')
cp.write_text(c, encoding='utf-8')
print('Patched src/model.py and src/config.py; added src/pooled_head.py.')
print('Backups: src/model.py.before_pooled_patch, src/config.py.before_pooled_patch')
