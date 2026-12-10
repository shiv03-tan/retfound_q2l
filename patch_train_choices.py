"""Allow --experiment p0 / p1 in train.py (fix for patch_pooled_baselines.py).

Safe to run while training: the running process has already loaded train.py.
  python patch_train_choices.py
Backup: train.py.before_choices_patch
"""
import shutil
import sys
from pathlib import Path

p = Path('train.py')
if not p.is_file():
    sys.exit('Run this from the retfound_q2l folder (train.py not found).')
s = p.read_text(encoding='utf-8')
old = 'choices=["a", "b", "c", "d", "j0", "j1", "j3", "j4", "j5"],'
new = 'choices=["a", "b", "c", "d", "p0", "p1", "j0", "j1", "j3", "j4", "j5"],'
if new in s:
    sys.exit('Already patched.')
if s.count(old) != 1:
    sys.exit('Could not find the experiment choices line exactly once; nothing changed.')
shutil.copyfile(p, 'train.py.before_choices_patch')
p.write_text(s.replace(old, new), encoding='utf-8')
print('Patched train.py: p0 and p1 are now accepted. Backup: train.py.before_choices_patch')
