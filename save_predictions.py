"""Save per-image test (and pooled validation) probabilities for one experiment.

Uses exactly the evaluation path of train.py: best_model.pth with EMA weights,
_collect_predictions(), and thresholds.json (or, if missing, thresholds
re-optimized on the pooled validation set, as train.py does).

  python save_predictions.py --experiment j1 --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth
  python save_predictions.py --experiment j1 --train-seed 52 --backbone-weights ...   (reads outputs/exp_j1_s52)
  python save_predictions.py --experiment j1 --mix-within-modality --train-seed 52 ...   (reads outputs/exp_j1_wm_s52)

Writes outputs/<exp>/predictions.npz containing, per modality m in {cfp, uwf}:
  test_<m>_probs (N,7), test_<m>_labels (N,7), test_<m>_images (N,)
plus val_probs, val_labels and the thresholds used. It also prints the test
macro-F1, which must match results.json for the run (a built-in check).
Run one experiment at a time while no training is using the GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config, LESION_NAMES          # noqa: E402
from src.dataset import build_dataloaders                # noqa: E402
from src.model import Q2LLesionModel                     # noqa: E402
from src.metrics import compute_metrics                  # noqa: E402
from src.threshold import _collect_predictions, optimize_thresholds  # noqa: E402
from src.utils import set_seed                           # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', '-e', required=True)
    p.add_argument('--project-root', default='.')
    p.add_argument('--backbone-weights', default=None)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--train-seed', type=int, default=None, help='reads outputs/<exp>_s<seed>')
    p.add_argument('--mix-within-modality', action='store_true', help='reads outputs/<exp>_wm[_s<seed>]')
    a = p.parse_args()

    cfg = get_config(a.experiment, a.project_root)
    if a.mix_within_modality:
        cfg.experiment = f'{cfg.experiment}_wm'
    if a.train_seed is not None:
        cfg.experiment = f'{cfg.experiment}_s{a.train_seed}'
    cfg.num_workers = a.num_workers
    set_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = cfg.output_dir
    ckpt_path = out / 'best_model.pth'
    if not ckpt_path.is_file():
        sys.exit(f'{ckpt_path} not found')

    _, val_loader, test_loaders = build_dataloaders(cfg)
    model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    key = 'ema_state_dict' if 'ema_state_dict' in ckpt else 'model_state_dict'
    model.load_state_dict(ckpt[key])
    epoch = ckpt.get('epoch', '?')
    del ckpt
    model = model.to(device).eval()
    print(f'{cfg.experiment}: loaded {key} from epoch {epoch}')

    thr_path = out / 'thresholds.json'
    val_probs, val_labels = _collect_predictions(model, val_loader, device, cfg.use_amp)
    if thr_path.is_file():
        thresholds = json.loads(thr_path.read_text())
        thr_source = 'thresholds.json'
    else:
        thresholds = optimize_thresholds(val_probs, val_labels)
        thr_source = 're-optimized on pooled validation set (thresholds.json missing)'
        thr_path.write_text(json.dumps(thresholds, indent=2))
    print(f'thresholds: {thr_source}')

    save = {'val_probs': val_probs, 'val_labels': val_labels,
            'thresholds': np.array([thresholds[n] for n in LESION_NAMES]),
            'lesion_names': np.array(LESION_NAMES)}
    summary = {}
    for m, loader in test_loaders.items():
        probs, labels = _collect_predictions(model, loader, device, cfg.use_amp)
        images = loader.dataset.df['image'].astype(str).to_numpy()
        if len(images) != len(probs):
            sys.exit(f'{m}: {len(images)} image names but {len(probs)} predictions')
        save[f'test_{m}_probs'], save[f'test_{m}_labels'], save[f'test_{m}_images'] = probs, labels, images
        f1 = compute_metrics(probs, labels, thresholds=thresholds)['macro_f1']
        summary[m] = round(float(f1), 4)
        print(f'test {m}: n={len(probs)}  macro-F1 at thresholds = {f1:.4f}')

    np.savez_compressed(out / 'predictions.npz', **save)
    res = out / 'results.json'
    if res.is_file():
        ref = json.loads(res.read_text())
        for m, f1 in summary.items():
            r = ref.get(m, {}).get('metrics_at_optimized', {}).get('macro_f1')
            if r is not None:
                ok = abs(r - f1) < 1e-3
                print(f'check {m}: results.json {r:.4f} vs now {f1:.4f} -> {"OK" if ok else "MISMATCH"}')
    print(f'saved {out / "predictions.npz"}')


if __name__ == '__main__':
    main()
