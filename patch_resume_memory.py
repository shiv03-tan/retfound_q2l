"""Free the resume checkpoint from GPU memory after it has been restored.

train.py loads the checkpoint onto the GPU and keeps the dict alive for the
whole run, so a resumed run holds a second copy of the weights, EMA and
optimizer state (about 3 GB). On a 12 GB card this fills the GPU, Windows then
spills to system memory, and training slows down sharply.

This adds two lines after the resume summary:  del ckpt  and  empty_cache().
Training results are unchanged. A backup is kept as train.py.before_resume_patch.

  python patch_resume_memory.py
"""
import shutil
import sys
from pathlib import Path

p = Path('train.py')
if not p.is_file():
    sys.exit('Run this from the retfound_q2l folder (train.py not found).')
s = p.read_text(encoding='utf-8')
if '# free resume checkpoint (patch)' in s:
    sys.exit('Already patched.')
anchor = ('        logger.info(f"  GradScaler state      : {_scaler_status}")\n'
          '        logger.info("=" * 70)\n')
if s.count(anchor) != 1:
    sys.exit('Could not find the resume summary block exactly once. Nothing changed.')
add = ('        # free resume checkpoint (patch): it holds a full extra copy on the GPU\n'
       '        del ckpt\n'
       '        torch.cuda.empty_cache()\n')
shutil.copyfile(p, 'train.py.before_resume_patch')
p.write_text(s.replace(anchor, anchor + add), encoding='utf-8')
print('Patched train.py. Backup: train.py.before_resume_patch')
