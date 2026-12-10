"""Copy selected MMRDR test images for the paper figures into figure_images.zip.
Run from C:\\Research\\retfound_q2l in the (mmrdr) environment:
    python collect_figure_images.py
If it reports NOT FOUND, give the two image folders explicitly:
    python collect_figure_images.py "<CFP image folder>" "<UWF image folder>"
Send me the file figure_images.zip that it creates.
"""
import os, shutil, sys, zipfile
sys.path.insert(0, '.')
from src.config import get_config
PICK = {
 "cfp": {
  "img/ts000026.jpg": [
   "MA"
  ],
  "img/ts001163.jpg": [
   "MA"
  ],
  "img/ts000384.jpg": [
   "MA"
  ],
  "img/ts000386.jpg": [
   "HE"
  ],
  "img/ts000681.jpg": [
   "HE"
  ],
  "img/ts001473.jpg": [
   "HE"
  ],
  "img/ts001301.jpg": [
   "IH"
  ],
  "img/ts001509.jpg": [
   "IH"
  ],
  "img/ts000175.jpg": [
   "IH"
  ],
  "img/ts002225.jpg": [
   "VBIRMA"
  ],
  "img/ts002104.jpg": [
   "VBIRMA"
  ],
  "img/ts000142.jpg": [
   "VBIRMA"
  ],
  "img/ts000014.jpg": [
   "NV"
  ],
  "img/ts002142.jpg": [
   "NV"
  ],
  "img/ts000399.jpg": [
   "NV"
  ],
  "img/ts000836.jpg": [
   "VH"
  ],
  "img/ts001352.jpg": [
   "VH"
  ],
  "img/ts001058.jpg": [
   "VH"
  ],
  "img/ts001522.jpg": [
   "RD"
  ],
  "img/ts000464.jpg": [
   "RD"
  ],
  "img/ts000841.jpg": [
   "RD",
   "RDcase"
  ],
  "img/ts000223.jpg": [
   "Normal"
  ],
  "img/ts001507.jpg": [
   "Normal"
  ],
  "img/ts000200.jpg": [
   "RDcase"
  ]
 },
 "uwf": {
  "img/ts000001.jpg": [
   "MA"
  ],
  "img/ts000008.jpg": [
   "MA"
  ],
  "img/ts000227.jpg": [
   "MA"
  ],
  "img/ts001511.jpg": [
   "HE"
  ],
  "img/ts000994.jpg": [
   "HE"
  ],
  "img/ts000563.jpg": [
   "HE"
  ],
  "img/ts001866.jpg": [
   "IH"
  ],
  "img/ts001895.jpg": [
   "IH"
  ],
  "img/ts001681.jpg": [
   "IH"
  ],
  "img/ts001492.jpg": [
   "VBIRMA"
  ],
  "img/ts000729.jpg": [
   "VBIRMA"
  ],
  "img/ts001699.jpg": [
   "VBIRMA"
  ],
  "img/ts001356.jpg": [
   "NV",
   "RD"
  ],
  "img/ts000631.jpg": [
   "NV",
   "RD"
  ],
  "img/ts000507.jpg": [
   "NV"
  ],
  "img/ts000351.jpg": [
   "VH"
  ],
  "img/ts000043.jpg": [
   "VH"
  ],
  "img/ts001052.jpg": [
   "VH"
  ],
  "img/ts001232.jpg": [
   "RD"
  ],
  "img/ts002255.jpg": [
   "Normal"
  ],
  "img/ts002378.jpg": [
   "Normal"
  ],
  "img/ts001574.jpg": [
   "RDcase"
  ],
  "img/ts001624.jpg": [
   "RDcase"
  ]
 }
}
cfg = get_config('d', '.')
roots = {'cfp': [getattr(cfg, a) for a in dir(cfg) if 'cfp' in a.lower() and isinstance(getattr(cfg, a), str) and os.path.isdir(str(getattr(cfg, a)))],
         'uwf': [getattr(cfg, a) for a in dir(cfg) if 'uwf' in a.lower() and isinstance(getattr(cfg, a), str) and os.path.isdir(str(getattr(cfg, a)))]}
if len(sys.argv) == 3:                      # optional: python collect_figure_images.py <CFP folder> <UWF folder>
    roots = {'cfp': [sys.argv[1]], 'uwf': [sys.argv[2]]}
print('Searching in:', roots)
out = 'figure_images'; os.makedirs(out, exist_ok=True); found = 0
for mod, items in PICK.items():
    want = {rel.replace('/', os.sep): tags for rel, tags in items.items()}
    for root in roots[mod]:
        for dp, _, fs in os.walk(root):
            for f in fs:
                full = os.path.join(dp, f)
                for rel, tags in list(want.items()):
                    if full.endswith(os.sep + rel) or full.endswith(rel):
                        dst = os.path.join(out, mod + '_' + '-'.join(tags) + '_' + os.path.basename(rel))
                        shutil.copy2(full, dst); found += 1; del want[rel]
    for rel in want: print('NOT FOUND', mod, rel)
with zipfile.ZipFile('figure_images.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(out)): z.write(os.path.join(out, f), f)
print('copied', found, 'images -> figure_images.zip')
