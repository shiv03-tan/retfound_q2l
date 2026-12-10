"""External test on FGADR (CFP): frozen models, frozen MMRDR thresholds.

Run AFTER all training has finished (uses the GPU, ~10 min per model):
  python fgadr_external_eval.py --fgadr C:/Datasets/FGADR --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

By default it evaluates exp_a_cfp and every outputs/exp_*_wm_s* folder that
has best_model.pth + thresholds.json. Or name folders: --experiments exp_j1_wm_s42 exp_j0_wm_s42

Label mapping (from fgadr_labels.csv, built by fgadr_build_labels.py):
  FGADR MA -> MA, EX (hard exudate) -> HE, HE (haemorrhage) -> IH  : primary
  FGADR NV -> NV, IRMA -> VB_IRMA (partial)                         : secondary;
      masks exist only for positives, so 'missing' is read as negative.
  VH, RD: not annotated in FGADR -> not evaluated.
Images get exactly the MMRDR test preprocessing (get_val_transform) and the
CFP modality id. Thresholds = each model's thresholds.json (never refitted).

Writes outputs/<exp>/fgadr_predictions.npz and outputs/fgadr_external.csv;
already-evaluated models are skipped (delete their npz to redo).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config, LESION_NAMES          # noqa: E402
from src.dataset import get_val_transform                # noqa: E402
from src.model import Q2LLesionModel                     # noqa: E402

MAP = {'MA': 'MA', 'EX': 'HE', 'HE': 'IH', 'IRMA': 'VB_IRMA', 'NV': 'NV'}  # FGADR col -> our lesion
PRIMARY = ['MA', 'HE', 'IH']
SECONDARY = ['NV', 'VB_IRMA']
CFP = 0


class FGADR(Dataset):
    def __init__(self, root, rows, transform):
        self.dir, self.rows, self.t = Path(root) / 'Seg-set' / 'Original_Images', rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.t(Image.open(self.dir / self.rows[i]['image']).convert('RGB')), i


def load_labels(fgadr):
    rows = list(csv.DictReader(open(Path(fgadr) / 'fgadr_labels.csv')))
    y = np.full((len(rows), len(LESION_NAMES)), -1, dtype=int)       # -1 = not annotated
    for c, ours in MAP.items():
        k = LESION_NAMES.index(ours)
        y[:, k] = [1 if r[c] == '1' else 0 for r in rows]           # '0' or 'missing' -> 0
    return rows, y


def base_name(folder):
    m = re.match(r'exp_([a-z]\d?)', folder)
    if folder == 'exp_a_cfp':
        return 'a'
    if not m:
        sys.exit(f'Cannot tell the experiment of {folder}')
    return m.group(1)


def metrics(p, y, thr):
    out = {}
    for name in PRIMARY + SECONDARY:
        k = LESION_NAMES.index(name)
        yy, pp, t = y[:, k], p[:, k], thr[name]
        pred = pp >= t
        tp, fp = int((pred & (yy == 1)).sum()), int((pred & (yy == 0)).sum())
        fn, tn = int((~pred & (yy == 1)).sum()), int((~pred & (yy == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        sens = tp / (tp + fn) if tp + fn else 0.0
        out[name] = dict(n_pos=int(yy.sum()), n_neg=int((yy == 0).sum()), threshold=t,
                         auroc=roc_auc_score(yy, pp), ap=average_precision_score(yy, pp),
                         f1=2 * prec * sens / (prec + sens) if prec + sens else 0.0,
                         sensitivity=sens, specificity=tn / (tn + fp) if tn + fp else 0.0, precision=prec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fgadr', required=True)
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--experiments', nargs='*', default=None)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=16)
    a = ap.parse_args()

    rows, y = load_labels(a.fgadr)
    print(f'FGADR: {len(rows)} images; positives ' +
          ', '.join(f'{n}={int((y[:, LESION_NAMES.index(n)] == 1).sum())}' for n in PRIMARY + SECONDARY))
    out_root = Path(a.project_root) / 'outputs'
    exps = a.experiments or (['exp_a_cfp'] + sorted(d.name for d in out_root.glob('exp_*_wm_s*')))
    exps = [e for e in exps if (out_root / e / 'best_model.pth').is_file() and (out_root / e / 'thresholds.json').is_file()]
    print('models:', ', '.join(exps))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = []
    for e in exps:
        d = out_root / e
        thr = json.loads((d / 'thresholds.json').read_text())
        npz = d / 'fgadr_predictions.npz'
        if npz.is_file():
            p = np.load(npz)['probs']
            print(f'{e}: using saved {npz.name}')
        else:
            cfg = get_config(base_name(e), a.project_root)
            model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
            ck = torch.load(d / 'best_model.pth', map_location='cpu', weights_only=False)
            model.load_state_dict(ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict'])
            del ck
            model = model.to(device).eval()
            dl = DataLoader(FGADR(a.fgadr, rows, get_val_transform(cfg.image_size)), batch_size=a.batch_size,
                            shuffle=False, num_workers=a.num_workers, pin_memory=True)
            p = np.zeros((len(rows), len(LESION_NAMES)), dtype=np.float32)
            with torch.no_grad():
                for x, idx in dl:
                    mod = torch.full((x.size(0),), CFP, dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type='cuda', enabled=getattr(cfg, 'use_amp', True)):
                        p[idx.numpy()] = torch.sigmoid(model(x.to(device), mod)).float().cpu().numpy()
            np.savez_compressed(npz, probs=p, labels=y, images=np.array([r['image'] for r in rows]))
            del model
            torch.cuda.empty_cache()
        m = metrics(p, y, thr)
        for name, v in m.items():
            results.append(dict(experiment=e, lesion=name, group='primary' if name in PRIMARY else 'secondary', **v))
        mp = np.mean([m[n]['ap'] for n in PRIMARY])
        ma = np.mean([m[n]['auroc'] for n in PRIMARY])
        mf = np.mean([m[n]['f1'] for n in PRIMARY])
        print(f'{e:18s} primary (MA, HE, IH): macro-AP {mp:.4f}  macro-AUROC {ma:.4f}  macro-F1 {mf:.4f} | '
              f'NV AP {m["NV"]["ap"]:.4f}  IRMA AP {m["VB_IRMA"]["ap"]:.4f}')

    out = out_root / 'fgadr_external.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
