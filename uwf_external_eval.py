"""External UWF check on the Ultra-wide-field (SLO) DR dataset (grade labels only).

The dataset has no lesion labels, only Normal / NPDR / PDR folders, so this is an
indirect, grade-level check that was fixed before looking at any result:
  (1) DR vs normal : score = max(p_MA, p_HE, p_IH)     -> AUROC
  (2) PDR vs NPDR  : score = max(p_NV, p_VH)           -> AUROC
Every image is used: none of the models was trained on this dataset. Models are
frozen; nothing is re-fitted. The modality is set to UWF for every image.

Run from C:\\Research\\retfound_q2l in the (mmrdr) environment, when NO training
is using the GPU (about 5-10 minutes per model):

  python uwf_external_eval.py --data "C:/Datasets/Ultra-wide-field (SLO) fundus image dataset for intelligent diabetic retinopathy system/Ultra-wide-field (SLO) fundus image dataset for intelligent diabetic retinopathy system/diabetic retinopathy" --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

Outputs (send all of them back):
  outputs/uwf_external/<experiment>.npz   probabilities, grades, image names
  outputs/uwf_external/summary.csv        AUROC of both checks for every model
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config                      # noqa: E402
from src.dataset import LesionDataset, get_val_transform  # noqa: E402
from src.model import Q2LLesionModel                   # noqa: E402
from src.threshold import _collect_predictions         # noqa: E402

LESIONS = ['MA', 'HE', 'IH', 'VB_IRMA', 'NV', 'VH', 'RD']
GRADE_DIRS = {'Normal512': 0, 'NPDR512': 1, 'PDR512': 2}
DEFAULT_EXPS = ['b', 'b_pool', 'p0', 'p1', 'j0', 'j1', 'j5', 'd']


def auroc(y, s):
    """Mann-Whitney AUROC with ties counted as one half."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    sv = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder that contains Normal512, NPDR512, PDR512')
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--experiments', nargs='+', default=DEFAULT_EXPS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62])
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-workers', type=int, default=4)
    a = ap.parse_args()

    root = Path(a.data)
    rows = []
    for d, g in GRADE_DIRS.items():
        folder = root / d
        if not folder.is_dir():
            sys.exit(f'Folder not found: {folder}')
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'):
                rows.append({'image': f'{d}/{f.name}', 'lesion': '[0, 0, 0, 0, 0, 0, 0]', 'grade': g})
    df = pd.DataFrame(rows)
    counts = df.grade.value_counts().sort_index().to_dict()
    print(f'Images: {len(df)}  (normal {counts.get(0, 0)}, NPDR {counts.get(1, 0)}, PDR {counts.get(2, 0)})')

    if not torch.cuda.is_available():
        sys.exit('CUDA is not available - run "conda activate mmrdr" first (this would be very slow on the CPU).')
    device = torch.device('cuda')
    out_dir = Path(a.project_root) / 'outputs' / 'uwf_external'
    out_dir.mkdir(parents=True, exist_ok=True)
    grades = df.grade.values
    summary = []

    for exp in a.experiments:
        for seed in a.seeds:
            cfg = get_config(exp, a.project_root)
            if 'uwf' not in cfg.modalities:
                print(f'skip {exp}: not trained on UWF')
                break
            base = cfg.experiment
            cfg.experiment = f'{base}_wm_s{seed}'
            ck_path = Path(cfg.output_dir) / 'best_model.pth'
            if not ck_path.is_file() and seed == 42:
                # the first seed-42 specialist runs were saved without the _wm_s42 suffix
                cfg.experiment = base
                ck_path = Path(cfg.output_dir) / 'best_model.pth'
                if ck_path.is_file():
                    print(f'  using {cfg.output_dir} for {base} seed 42')
            if not ck_path.is_file():
                print(f'skip {base} seed {seed}: no best_model.pth found')
                continue
            ds = LesionDataset(df[['image', 'lesion']], root, 'uwf',
                               get_val_transform(512, getattr(cfg, 'preprocess', 'resize')))
            loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                                num_workers=a.num_workers, pin_memory=True)
            model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            model.load_state_dict(ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict'])
            del ck
            model = model.to(device).eval()
            probs, _ = _collect_predictions(model, loader, device, cfg.use_amp)
            probs = np.asarray(probs, dtype=np.float32)
            np.savez_compressed(out_dir / f'{base}_s{seed}.npz', probs=probs, grades=grades,
                                images=df.image.values.astype(str), lesion_names=np.array(LESIONS))

            dr_score = probs[:, [0, 1, 2]].max(1)
            pdr_score = probs[:, [4, 5]].max(1)
            npdr_pdr = grades > 0
            row = {'experiment': base, 'seed': seed,
                   'auroc_dr_vs_normal': auroc(grades > 0, dr_score),
                   'auroc_pdr_vs_npdr': auroc(grades[npdr_pdr] == 2, pdr_score[npdr_pdr])}
            for k, n in enumerate(LESIONS):
                row[f'mean_p_{n}_normal'] = float(probs[grades == 0, k].mean())
                row[f'mean_p_{n}_npdr'] = float(probs[grades == 1, k].mean())
                row[f'mean_p_{n}_pdr'] = float(probs[grades == 2, k].mean())
            summary.append(row)
            print(f"  {base} seed {seed}: DR vs normal AUROC {row['auroc_dr_vs_normal']:.3f} | "
                  f"PDR vs NPDR AUROC {row['auroc_pdr_vs_npdr']:.3f}")
            del model
            torch.cuda.empty_cache()
            pd.DataFrame(summary).to_csv(out_dir / 'summary.csv', index=False)

    print(f'\nSaved {out_dir / "summary.csv"} and one .npz per model.')


if __name__ == '__main__':
    main()
