"""Query-dependence interventions for trained J0 (shared queries) and J1 (LMQA) models.

Run from C:\\Research\\retfound_q2l in the (mmrdr) environment, ONLY while no
training uses the GPU (about 45-60 minutes for all six models):

  python query_dependence.py --seeds 42 52 62 --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

For each trained model it re-runs both test sets with the learned lesion queries
changed after training (no retraining, thresholds untouched):
  original : unchanged (must match predictions.npz)
  mean     : every lesion slot receives the mean query over the seven lesions
  zero     : all queries set to zero
  permuted : queries moved one lesion slot along (lesion k receives the query of
             lesion k+1); the per-lesion classifiers stay where they are
  none     : J1 only - lesion-modality residuals removed (shared queries)
  common   : J1 only - every lesion receives the residual averaged over lesions

It only SAVES the predicted probabilities, one file per model:
  outputs/query_dependence/<experiment>.npz
with keys '<variant>_<cfp|uwf>_probs' and '<cfp|uwf>_labels'.
All metrics are computed afterwards from these files.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config                      # noqa: E402
from src.dataset import build_dataloaders              # noqa: E402
from src.model import Q2LLesionModel                   # noqa: E402
from src.threshold import _collect_predictions         # noqa: E402
from src.utils import set_seed                         # noqa: E402

KEY_Q = 'q_shared'
KEY_D = 'delta_q'


def variants_for(adapter, exp):
    """Return {name: (q_shared, delta_q or None)} built from the trained parameters."""
    q = getattr(adapter, KEY_Q).data.clone()                      # (K, D)
    d = getattr(adapter, KEY_D).data.clone() if hasattr(adapter, KEY_D) and getattr(adapter, KEY_D) is not None else None
    out = {'original': (q, d),
           'mean': (q.mean(0, keepdim=True).expand_as(q).clone(),
                    None if d is None else d.mean(0, keepdim=True).expand_as(d).clone()),
           'zero': (torch.zeros_like(q), None if d is None else torch.zeros_like(d)),
           'permuted': (torch.roll(q, shifts=-1, dims=0), None if d is None else torch.roll(d, shifts=-1, dims=0))}
    if exp == 'j1':
        out['none'] = (q, torch.zeros_like(d))
        out['common'] = (q, d.mean(0, keepdim=True).expand_as(d).clone())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62])
    ap.add_argument('--experiments', nargs='+', default=['j0', 'j1'])
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--num-workers', type=int, default=4)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(a.project_root) / 'outputs' / 'query_dependence'
    out_dir.mkdir(parents=True, exist_ok=True)

    for exp in a.experiments:
        for seed in a.seeds:
            cfg = get_config(exp, a.project_root)
            cfg.experiment = f'{cfg.experiment}_wm_s{seed}'
            cfg.num_workers = a.num_workers
            folder = cfg.output_dir
            ck_path = Path(folder) / 'best_model.pth'
            if not ck_path.is_file():
                print(f'skip {cfg.experiment}: {ck_path} not found')
                continue
            set_seed(cfg.seed)
            _, _, test_loaders = build_dataloaders(cfg)
            model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            model.load_state_dict(ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict'])
            del ck
            model = model.to(device).eval()
            adapter = model.decoder.query_adapter
            if adapter is None or not hasattr(adapter, KEY_Q):
                sys.exit(f'{cfg.experiment}: decoder.query_adapter.q_shared not found - send me src/lesion_query_adapter.py')
            q0 = getattr(adapter, KEY_Q).data.clone()
            d0 = getattr(adapter, KEY_D).data.clone() if hasattr(adapter, KEY_D) and getattr(adapter, KEY_D) is not None else None
            saved = {}
            ref = None
            pred_file = Path(folder) / 'predictions.npz'
            if pred_file.is_file():
                ref = np.load(pred_file, allow_pickle=True)
            print(f'\n===== {cfg.experiment} =====')
            for name, (qv, dv) in variants_for(adapter, exp).items():
                getattr(adapter, KEY_Q).data.copy_(qv)
                if dv is not None:
                    getattr(adapter, KEY_D).data.copy_(dv)
                for mn, loader in test_loaders.items():
                    probs, labels = _collect_predictions(model, loader, device, cfg.use_amp)
                    saved[f'{name}_{mn}_probs'] = probs.astype(np.float32)
                    saved[f'{mn}_labels'] = labels.astype(np.uint8)
                    if name == 'original' and ref is not None:
                        diff = float(np.abs(ref[f'test_{mn}_probs'].astype(np.float32) - probs).max())
                        print(f'  check {mn}: max |p - predictions.npz| = {diff:.2e}')
                print(f'  {name}: done')
            getattr(adapter, KEY_Q).data.copy_(q0)
            if d0 is not None:
                getattr(adapter, KEY_D).data.copy_(d0)
            np.savez_compressed(out_dir / f'{cfg.experiment}.npz', **saved)
            print(f'  saved {out_dir / (cfg.experiment + ".npz")}')
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
