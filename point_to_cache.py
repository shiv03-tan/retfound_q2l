"""Point retfound_q2l's src/config.py at the 512x512 image caches (or back).

  python point_to_cache.py          # switch to MMRDR-CFP-512 / MMRDR-UWF-512
  python point_to_cache.py --undo   # restore the original src/config.py

Changes only the two default dataset folders, keeps a backup at
src/config.py.original, and refuses to run if the expected lines are not found.
"""
import shutil
import sys
from pathlib import Path

CFG = Path('src/config.py')
BACKUP = Path('src/config.py.original')
PAIRS = [('"C:/Datasets/MMRDR/MMRDR-CFP"', '"C:/Datasets/MMRDR/MMRDR-CFP-512"'),
         ('"C:/Datasets/MMRDR/MMRDR-UWF"', '"C:/Datasets/MMRDR/MMRDR-UWF-512"')]

if not CFG.is_file():
    sys.exit('Run this from the retfound_q2l folder (src/config.py not found).')

if '--undo' in sys.argv:
    if not BACKUP.is_file():
        sys.exit('No backup found; nothing to undo.')
    shutil.copyfile(BACKUP, CFG)
    print('Restored the original src/config.py')
    sys.exit()

text = CFG.read_text(encoding='utf-8')
if all(new in text for _, new in PAIRS):
    print('src/config.py already points to the caches.')
    sys.exit()
for old, _ in PAIRS:
    if text.count(old) != 1:
        sys.exit(f'Expected exactly one {old} in src/config.py, found {text.count(old)}. Nothing changed.')
for folder in ('C:/Datasets/MMRDR/MMRDR-CFP-512', 'C:/Datasets/MMRDR/MMRDR-UWF-512'):
    if not (Path(folder) / 'cache_info.json').is_file():
        sys.exit(f'{folder} is not a finished cache (cache_info.json missing). Nothing changed.')
if not BACKUP.exists():
    shutil.copyfile(CFG, BACKUP)
for old, new in PAIRS:
    text = text.replace(old, new)
CFG.write_text(text, encoding='utf-8')
print('src/config.py now uses:')
for line in text.splitlines():
    if '-512' in line:
        print('   ', line.strip())
print(f'Original saved as {BACKUP}. Undo with: python point_to_cache.py --undo')
