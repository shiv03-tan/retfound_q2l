"""Build image-level lesion labels from the FGADR Seg-set masks (CPU only).

  python fgadr_build_labels.py --root C:/Datasets/FGADR/Seg-set

1. Lists the sub-folders of --root and how many files each holds.
2. Finds the image folder and one mask folder per lesion by name.
3. For every image and lesion: mask present? any lesion pixels?
     positive = mask present with at least one non-zero pixel
     negative = mask present and all zero
     missing  = no mask file for that image (meaning NOT assumed)
4. Writes fgadr_labels.csv next to --root and prints a summary.
No labels are guessed: missing masks stay 'missing' until we decide.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

LESIONS = {  # FGADR name -> (our label, folder-name keywords)
    'MA':   ('MA',         ['microaneurysm']),
    'HE':   ('IH',         ['hemohedge', 'hemorrhage', 'haemorrhage', 'hemorrhage', 'hemo']),
    'EX':   ('HE',         ['hardexudate', 'hard_exudate', 'hard']),
    'SE':   ('SE (unused)', ['softexudate', 'soft_exudate', 'soft']),
    'IRMA': ('VB_IRMA (partial)', ['irma']),
    'NV':   ('NV',         ['neovascular']),
}
IMG_EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def files_in(d):
    return {p.stem: p for p in d.iterdir() if p.suffix.lower() in IMG_EXT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--grades', type=Path, default=None, help='DR_Seg_Grading_Label.csv (auto-found if omitted)')
    a = ap.parse_args()
    root = a.root
    if not root.is_dir():
        sys.exit(f'{root} not found')

    subdirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith('__'))
    print(f'Folders in {root}:')
    for d in subdirs:
        print(f'  {d.name:40s} {len(files_in(d)):5d} image files')
    for f in sorted(p for p in root.iterdir() if p.is_file()):
        print(f'  [file] {f.name}')

    img_dir = next((d for d in subdirs if 'original' in d.name.lower()), None) \
        or next((d for d in subdirs if 'image' in d.name.lower() and 'mask' not in d.name.lower()), None)
    if img_dir is None:
        sys.exit('Could not identify the image folder. Send me the folder list above.')
    found = {}
    for k, (_, keys) in LESIONS.items():
        cand = [d for d in subdirs if d is not img_dir and any(x in d.name.lower().replace(' ', '') for x in keys)]
        if len(cand) != 1:
            sys.exit(f'Could not identify exactly one mask folder for {k} (found {[c.name for c in cand]}). '
                     'Send me the folder list above.')
        found[k] = cand[0]
    print(f'\nimages: {img_dir.name}')
    for k, d in found.items():
        print(f'{k:5s} -> {d.name}  (our label: {LESIONS[k][0]})')

    grades = {}
    gpath = a.grades or next(iter(sorted(root.parent.rglob('DR_Seg_Grading_Label.csv'))), None)
    if gpath and gpath.is_file():
        for row in csv.reader(open(gpath)):
            if len(row) >= 2:
                grades[Path(row[0]).stem] = row[1]
        print(f'grades: {gpath} ({len(grades)} rows)')

    images = files_in(img_dir)
    masks = {k: files_in(d) for k, d in found.items()}
    rows, stat = [], {k: Counter() for k in found}
    for i, stem in enumerate(sorted(images)):
        row = {'image': images[stem].name, 'grade': grades.get(stem, '')}
        for k in found:
            mp = masks[k].get(stem)
            if mp is None:
                v = 'missing'
            else:
                m = np.asarray(Image.open(mp).convert('L'))
                v = '1' if (m > 0).any() else '0'
            row[k] = v
            stat[k][v] += 1
        rows.append(row)
        if (i + 1) % 300 == 0:
            print(f'  {i + 1}/{len(images)} images read')

    out = root.parent / 'fgadr_labels.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'grade'] + list(found))
        w.writeheader()
        w.writerows(rows)

    print(f'\n{len(rows)} images. Per lesion: positive (1) / empty mask (0) / no mask file (missing)')
    for k in found:
        s = stat[k]
        print(f'  {k:5s} ({LESIONS[k][0]:18s}) 1={s["1"]:5d}  0={s["0"]:5d}  missing={s["missing"]:5d}')
    if grades:
        g0 = [r for r in rows if r['grade'] == '0']
        bad = sum(any(r[k] == '1' for k in found) for r in g0)
        print(f'\nGrade-0 images: {len(g0)}; with any lesion mask positive: {bad}')
        for g in '01234':
            sub = [r for r in rows if r['grade'] == g]
            miss = sum(all(r[k] == 'missing' for k in found) for r in sub)
            print(f'  grade {g}: {len(sub):4d} images, {miss:4d} with no mask file at all')
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()
