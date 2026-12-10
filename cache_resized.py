"""Pre-resize MMRDR images once so training stops decoding full-size JPEGs every epoch.

Why this is exact for retfound_q2l: in src/dataset.py the FIRST step of both
get_train_transform and get_val_transform is transforms.Resize((512, 512)); every
augmentation comes after it. This script applies that same Resize once and stores
the result losslessly (PNG data). At training time Resize((512, 512)) of a
512x512 image is a no-op, so the model receives the same pixels as before.

Cached files keep their ORIGINAL relative paths and names (e.g. img/tr000001.jpg)
so the CSV is copied byte-for-byte and the train/val/test split cannot change.
The file contents are PNG; PIL reads them by content, not by extension.

Usage (run with the same PIL/torchvision you train with):
  python cache_resized.py --src C:/Datasets/MMRDR/MMRDR-UWF --dst C:/Datasets/MMRDR/MMRDR-UWF-512 --csv UWF_clean.csv
  python cache_resized.py --src C:/Datasets/MMRDR/MMRDR-CFP --dst C:/Datasets/MMRDR/MMRDR-CFP-512 --csv FP.csv
  python cache_resized.py --dst C:/Datasets/MMRDR/MMRDR-UWF-512 --src C:/Datasets/MMRDR/MMRDR-UWF --csv UWF_clean.csv --verify 200

Re-running skips images that are already cached, so it can be interrupted safely.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SIZE = 512


def _resize():
    from torchvision import transforms
    return transforms.Resize((SIZE, SIZE))


def _one(job):
    src, dst = job
    if os.path.exists(dst):
        return 'skip'
    from PIL import Image
    with Image.open(src) as im:
        out = _resize()(im.convert('RGB'))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.part'
    out.save(tmp, format='PNG', compress_level=1)
    os.replace(tmp, dst)
    return 'done'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def image_list(csv_path):
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'image' not in rows[0]:
        raise ValueError(f'{csv_path} has no "image" column')
    names = sorted({r['image'].strip().replace('\\', '/') for r in rows})
    for n in names:
        if '..' in n or n.startswith('/'):
            raise ValueError(f'Unsafe image path in CSV: {n}')
    return names


def verify(src_root, dst_root, names, n):
    """Compare the val-transform tensors of original and cached images."""
    import torch
    from PIL import Image
    from torchvision import transforms
    val = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
                              transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    pick = random.Random(0).sample(names, min(n, len(names)))
    worst = 0.0
    for name in pick:
        with Image.open(src_root / name) as a, Image.open(dst_root / name) as b:
            ta, tb = val(a.convert('RGB')), val(b.convert('RGB'))
        worst = max(worst, float((ta - tb).abs().max()))
    print(f'verified {len(pick)} images: max abs difference = {worst}')
    if worst != 0.0:
        sys.exit('MISMATCH: cached images differ from the originals; do not train on this cache')
    print('OK: cached images give identical model inputs')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, required=True, help='folder holding the CSV and img/')
    p.add_argument('--dst', type=Path, required=True, help='new folder for the 512x512 cache')
    p.add_argument('--csv', required=True, help='CSV file name inside --src (FP.csv or UWF_clean.csv)')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--verify', type=int, default=0, help='only verify N random cached images')
    a = p.parse_args()
    if a.src.resolve() == a.dst.resolve():
        p.error('--dst must be a different folder from --src')
    csv_src = a.src / a.csv
    names = image_list(csv_src)

    if a.verify:
        verify(a.src, a.dst, names, a.verify)
        return

    missing = [n for n in names if not (a.src / n).is_file()]
    if missing:
        print(f'WARNING: {len(missing)} images listed in the CSV are missing in --src, e.g. {missing[:3]}')
        print('Training would fail on these (test images are only read at the very end of a run).')
        names = [n for n in names if n not in set(missing)]

    a.dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(csv_src, a.dst / a.csv)  # byte-identical CSV, so the split is unchanged
    jobs = [(str(a.src / n), str(a.dst / n)) for n in names]
    start, counts = time.time(), {'done': 0, 'skip': 0}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, r in enumerate(pool.map(_one, jobs, chunksize=16), 1):
            counts[r] += 1
            if i % 500 == 0 or i == len(jobs):
                rate = counts['done'] / max(time.time() - start, 1e-6)
                print(f'{i}/{len(jobs)} images ({counts["done"]} new, {counts["skip"]} already cached, '
                      f'{rate:.1f} img/s)', flush=True)

    import PIL, torchvision
    info = {'size': SIZE, 'resize': 'torchvision.transforms.Resize((512, 512)) on PIL RGB, as in src/dataset.py',
            'storage': 'lossless PNG data under the original file names',
            'csv': a.csv, 'csv_sha256': sha256(a.dst / a.csv), 'images': len(names), 'missing_in_src': len(missing),
            'PIL': PIL.__version__, 'torchvision': torchvision.__version__,
            'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    (a.dst / 'cache_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))
    print(f'Next: python {Path(__file__).name} --src "{a.src}" --dst "{a.dst}" --csv {a.csv} --verify 200')


if __name__ == '__main__':
    main()
