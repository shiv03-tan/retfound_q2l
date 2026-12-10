"""Add the extra-experiment variants to the RETFound-Q2L code.

Run ONCE from C:\\Research\\retfound_q2l in the (mmrdr) environment:
    python patch_extra_experiments.py

New experiment names (use them with --experiment in train.py and save_predictions.py):
  <exp>_pad    same model, but each image is padded to a square with black
               borders (aspect ratio kept) before resizing to 512x512.
               Output folder: outputs/exp_<exp>_pad_wm_s<seed>
  <exp>_imnet  same model and preprocessing, only a different folder name, for
               training with the ImageNet MAE ViT-L weights passed through
               --backbone-weights. Output folder: outputs/exp_<exp>_imnet_wm_s<seed>
where <exp> is a, b, p0, p1, j0, j1 or j5. Existing experiments are unchanged.

Backups: src/config.py.before_extra, src/dataset.py.before_extra and
<script>.before_extra for every script whose --experiment choices are extended.
"""
import re
import shutil
import sys
from pathlib import Path

BASES = ["a", "b", "p0", "p1", "j0", "j1", "j5"]
NEW = [f"{b}_{s}" for s in ("pad", "imnet") for b in BASES]

root = Path('.')
cfg_p = root / 'src' / 'config.py'
ds_p = root / 'src' / 'dataset.py'
if not cfg_p.is_file() or not ds_p.is_file():
    sys.exit('Run this from the retfound_q2l folder (src/config.py not found).')

cfg = cfg_p.read_text(encoding='utf-8')
ds = ds_p.read_text(encoding='utf-8')
if 'preprocess: str' in cfg:
    sys.exit('Already patched.')

# ---------- config.py ----------
a1 = '    head_type: str = "q2l"\n'
a2 = 'def get_config(experiment: str, project_root: str = ".") -> Config:\n'
for a in (a1, a2):
    if cfg.count(a) != 1:
        sys.exit(f'config.py: anchor not found exactly once, nothing changed:\n{a}')
cfg = cfg.replace(a1, a1 + '    # "resize" (default, direct resize) or "pad" (pad to square, then resize)\n'
                          '    preprocess: str = "resize"\n')
cfg = cfg.replace(a2, 'def _get_config_base(experiment: str, project_root: str = ".") -> Config:\n')
cfg += '''

def get_config(experiment: str, project_root: str = ".") -> Config:
    """Base experiments, plus <exp>_pad (pad-to-square preprocessing) and
    <exp>_imnet (separate folder for the ImageNet MAE backbone)."""
    for suffix in ("_pad", "_imnet"):
        if experiment.endswith(suffix):
            cfg = _get_config_base(experiment[: -len(suffix)], project_root)
            cfg.experiment = cfg.experiment + suffix
            if suffix == "_pad":
                cfg.preprocess = "pad"
            return cfg
    return _get_config_base(experiment, project_root)
'''

# ---------- dataset.py ----------
b1 = 'def get_train_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:\n    return transforms.Compose([\n        transforms.Resize((image_size, image_size)),\n'
b2 = 'def get_val_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:\n    return transforms.Compose([\n        transforms.Resize((image_size, image_size)),\n'
b3 = '    train_transform = get_train_transform(IMAGE_SIZE)\n    val_transform = get_val_transform(IMAGE_SIZE)\n'
for b in (b1, b2, b3):
    if ds.count(b) != 1:
        sys.exit(f'dataset.py: anchor not found exactly once, nothing changed:\n{b}')
pad_cls = '''class PadToSquare:
    """Pad a PIL image to a square with black borders, keeping the aspect ratio."""

    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        s = max(w, h)
        out = Image.new(img.mode, (s, s), 0)
        out.paste(img, ((s - w) // 2, (s - h) // 2))
        return out


def _pre(preprocess: str):
    return [PadToSquare()] if preprocess == "pad" else []


'''
ds = ds.replace(b1, pad_cls + 'def get_train_transform(image_size: int = IMAGE_SIZE, preprocess: str = "resize") -> transforms.Compose:\n'
                '    return transforms.Compose(_pre(preprocess) + [\n        transforms.Resize((image_size, image_size)),\n')
ds = ds.replace(b2, 'def get_val_transform(image_size: int = IMAGE_SIZE, preprocess: str = "resize") -> transforms.Compose:\n'
                '    return transforms.Compose(_pre(preprocess) + [\n        transforms.Resize((image_size, image_size)),\n')
ds = ds.replace(b3, '    _pp = getattr(cfg, "preprocess", "resize")\n'
                '    train_transform = get_train_transform(IMAGE_SIZE, _pp)\n'
                '    val_transform = get_val_transform(IMAGE_SIZE, _pp)\n')

# ---------- --experiment choices in the scripts ----------
script_edits = {}
for name in ('train.py', 'save_predictions.py', 'fgadr_external_eval.py', 'measure_cost.py'):
    p = root / name
    if not p.is_file():
        continue
    s = p.read_text(encoding='utf-8')
    m = re.search(r'choices=\[([^\]]*"j5"[^\]]*)\]', s)
    if not m:
        continue
    extra = ', '.join(f'"{n}"' for n in NEW)
    script_edits[p] = s[:m.end(1)] + ', ' + extra + s[m.end(1):]

# ---------- write everything ----------
shutil.copyfile(cfg_p, str(cfg_p) + '.before_extra')
shutil.copyfile(ds_p, str(ds_p) + '.before_extra')
cfg_p.write_text(cfg, encoding='utf-8')
ds_p.write_text(ds, encoding='utf-8')
for p, s in script_edits.items():
    shutil.copyfile(p, str(p) + '.before_extra')
    p.write_text(s, encoding='utf-8')
    print(f'Extended --experiment choices in {p.name}')

# ---------- self-check ----------
sys.path.insert(0, str(root.resolve()))
from src.config import get_config  # noqa: E402
from src.dataset import get_val_transform  # noqa: E402
for e in ('j1', 'j1_pad', 'p0_imnet', 'd'):
    c = get_config(e)
    print(f'  {e:9s} -> folder {c.experiment}, preprocess={c.preprocess}')
from PIL import Image as _I  # noqa: E402
t = get_val_transform(512, 'pad')(_I.new('RGB', (800, 500)))
print(f'  pad transform output shape: {tuple(t.shape)}')
print('Patch OK.')
