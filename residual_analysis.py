"""Analysis of the learned lesion-modality residuals of LMQA (J1) models.

Part 1 (CPU only, safe to run while training uses the GPU; needs ~4 GB free RAM):
  python residual_analysis.py --seeds 42 52 62 --stats-only

  For each outputs/exp_j1_wm_s<seed>/best_model.pth it reads q_shared (K,D) and
  delta_q (K,M,D) and reports, for the between-modality query difference
      d_k = q_k(CFP) - q_k(UWF) = delta_q[k,CFP] - delta_q[k,UWF]
  (which does not depend on how the shared part and the residuals are split):
    - ||d_k|| and ||d_k|| / ||q_k^shared|| per lesion,
    - pairwise cosine similarity of d_k between lesions (are directions lesion-specific?),
    - share of sum_k ||d_k||^2 explained by the common component mean_k d_k.

Part 2 (GPU, ~10 min per seed; run only when no training is running):
  python residual_analysis.py --seeds 42 52 62 --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

  Additionally re-evaluates each J1 model on the test sets with
    common : every lesion gets the same modality shift (lesion-specific part removed),
             delta_q[k,m] := q_bar_shift_m, chosen so that q_k(m) = q_k^shared + mean_j delta_q[j,m]
    none   : the residual removed entirely (delta_q = 0, i.e. shared queries)
  at the frozen thresholds, and reports macro-AP / macro-F1 changes. No retraining.

Writes outputs/residual_analysis.json and outputs/residual_analysis_summary.csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import LESION_NAMES  # noqa: E402

KEY_Q = 'decoder.query_adapter.q_shared'
KEY_D = 'decoder.query_adapter.delta_q'


def load_adapter_params(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict']
    q, d = sd[KEY_Q].float().clone(), sd[KEY_D].float().clone()
    del ck, sd
    return q, d


def stats(q, d):
    dk = d[:, 0, :] - d[:, 1, :]                      # (K, D), CFP index 0, UWF index 1
    nq = q.norm(dim=-1)
    nd = dk.norm(dim=-1)
    u = dk / nd.clamp_min(1e-12).unsqueeze(-1)
    cos = (u @ u.T).numpy()
    off = cos[~np.eye(len(cos), dtype=bool)]
    common = dk.mean(0, keepdim=True)
    share = float((common.norm() ** 2 * dk.shape[0]) / (nd ** 2).sum())
    return {
        'diff_norm': dict(zip(LESION_NAMES, nd.numpy().round(4).tolist())),
        'diff_norm_rel_to_shared': dict(zip(LESION_NAMES, (nd / nq).numpy().round(4).tolist())),
        'residual_norm_cfp': dict(zip(LESION_NAMES, d[:, 0, :].norm(dim=-1).numpy().round(4).tolist())),
        'residual_norm_uwf': dict(zip(LESION_NAMES, d[:, 1, :].norm(dim=-1).numpy().round(4).tolist())),
        'diff_cos_matrix': cos.round(3).tolist(),
        'diff_cos_offdiag_mean': float(off.mean()),
        'diff_cos_offdiag_min': float(off.min()),
        'diff_cos_offdiag_max': float(off.max()),
        'common_component_energy_share': round(share, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62])
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--stats-only', action='store_true')
    ap.add_argument('--backbone-weights', default=None)
    ap.add_argument('--num-workers', type=int, default=4)
    a = ap.parse_args()
    root = Path(a.project_root) / 'outputs'
    results, rows = {}, []

    for seed in a.seeds:
        folder = root / f'exp_j1_wm_s{seed}'
        if not (folder / 'best_model.pth').is_file():
            print(f'skip seed {seed}: no best_model.pth in {folder}')
            continue
        q, d = load_adapter_params(folder / 'best_model.pth')
        st = stats(q, d)
        results[f'seed_{seed}'] = {'stats': st}
        print(f'\n===== J1 seed {seed} =====')
        print('||d_k|| (CFP-UWF query difference):', st['diff_norm'])
        print('||d_k|| / ||q_shared||           :', st['diff_norm_rel_to_shared'])
        print(f"cosine(d_j, d_k), j!=k: mean {st['diff_cos_offdiag_mean']:.3f} "
              f"(min {st['diff_cos_offdiag_min']:.3f}, max {st['diff_cos_offdiag_max']:.3f})")
        print(f"energy share of the common shift  : {st['common_component_energy_share']:.3f}")
        rows.append({'seed': seed, 'variant': 'stats',
                     'diff_cos_mean': round(st['diff_cos_offdiag_mean'], 4),
                     'common_share': st['common_component_energy_share'],
                     'macro_ap_cfp': '', 'macro_f1_cfp': '', 'macro_ap_uwf': '', 'macro_f1_uwf': ''})

        if a.stats_only:
            continue
        if not a.backbone_weights:
            sys.exit('--backbone-weights is required unless --stats-only')
        from sklearn.metrics import average_precision_score
        from src.config import get_config
        from src.dataset import build_dataloaders
        from src.metrics import compute_metrics
        from src.model import Q2LLesionModel
        from src.threshold import _collect_predictions
        from src.utils import set_seed
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cfg = get_config('j1', a.project_root)
        cfg.experiment = f'{cfg.experiment}_wm_s{seed}'
        cfg.num_workers = a.num_workers
        set_seed(cfg.seed)
        thresholds = json.loads((folder / 'thresholds.json').read_text())
        _, _, test_loaders = build_dataloaders(cfg)
        model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
        ck = torch.load(folder / 'best_model.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict'])
        del ck
        model = model.to(device).eval()
        adapter = model.decoder.query_adapter
        orig = adapter.delta_q.data.clone()
        variants = {'original': orig,
                    'common': orig.mean(dim=0, keepdim=True).expand_as(orig).clone(),
                    'none': torch.zeros_like(orig)}
        res = {}
        for name, dq in variants.items():
            adapter.delta_q.data.copy_(dq)
            row = {'seed': seed, 'variant': name, 'diff_cos_mean': '', 'common_share': ''}
            for mn, loader in test_loaders.items():
                probs, labels = _collect_predictions(model, loader, device, cfg.use_amp)
                f1 = compute_metrics(probs, labels, thresholds=thresholds)['macro_f1']
                mAP = float(np.mean([average_precision_score(labels[:, k], probs[:, k])
                                     for k in range(labels.shape[1]) if labels[:, k].sum() > 0]))
                res[f'{name}_{mn}'] = {'macro_ap': mAP, 'macro_f1': float(f1)}
                row[f'macro_ap_{mn}'] = round(mAP, 4)
                row[f'macro_f1_{mn}'] = round(float(f1), 4)
                print(f'{name:8s} {mn}: AP {mAP:.4f}  F1 {f1:.4f}')
            rows.append(row)
        adapter.delta_q.data.copy_(orig)
        results[f'seed_{seed}']['interventions'] = res
        del model
        torch.cuda.empty_cache()

    (root / 'residual_analysis.json').write_text(json.dumps(results, indent=1))
    with open(root / 'residual_analysis_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'variant', 'diff_cos_mean', 'common_share',
                                          'macro_ap_cfp', 'macro_f1_cfp', 'macro_ap_uwf', 'macro_f1_uwf'])
        w.writeheader()
        w.writerows(rows)
    print(f'\nsaved {root / "residual_analysis.json"} and {root / "residual_analysis_summary.csv"}')


if __name__ == '__main__':
    main()
