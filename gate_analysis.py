"""Gate analysis and inference-time gate interventions for trained J5 (IMC-LQA) models.

Run from C:\\Research\\retfound_q2l in the (mmrdr) environment, ONLY while no
training is using the GPU (about 15-25 min per seed):

  python gate_analysis.py --seeds 42 52 62 --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

For each outputs/exp_j5_wm_s<seed> it:
  1. records the gates g_k(x,m) on the tuning (validation) set and on both test sets;
  2. reports gate mean/SD by lesion and modality, the share of gate variance that
     lies between images of the same lesion-modality pair, cross-lesion gate
     correlations, ||delta_q_{k,m}|| and the effective residual g_k*||delta_q||;
  3. re-runs the test sets with the gates
       none    : unchanged (must reproduce predictions.npz)
       zero    : g = 0   (shared queries)
       one     : g = 1   (static residual)
       mean    : g = lesion-modality mean on the tuning set (removes image dependence)
       shuffle : gates of other images of the same modality (3 random permutations)
     and reports test macro-AP and macro-F1 at the frozen thresholds.
Nothing is retrained and no thresholds are refitted.

Writes outputs/gate_analysis.json and outputs/gate_analysis_summary.csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config, LESION_NAMES          # noqa: E402
from src.dataset import build_dataloaders                # noqa: E402
from src.model import Q2LLesionModel                     # noqa: E402
from src.metrics import compute_metrics                  # noqa: E402
from src.threshold import _collect_predictions           # noqa: E402
from src.utils import set_seed                           # noqa: E402

MOD_NAMES = {0: 'cfp', 1: 'uwf'}


class GateControl:
    """Wraps LesionQueryAdapter.forward to record or replace the gates."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.orig = adapter.forward
        self.mode = 'none'
        self.records = []          # list of (gates (B,K), modality (B,))
        self.fixed = None          # tensor (M,K) of per-modality means
        self.replay = None         # np array (N,K) of gates to feed in order
        self.cursor = 0
        adapter.forward = self.forward

    def forward(self, modality_idx, patch_tokens=None, pooled_content=None, force_gate=None):
        out = self.orig(modality_idx, patch_tokens=patch_tokens, pooled_content=pooled_content)
        g = out['gates']
        if self.mode == 'record':
            self.records.append((g.detach().float().cpu(), modality_idx.detach().cpu()))
            return out
        if self.mode == 'none':
            return out
        if self.mode == 'zero':
            g2 = torch.zeros_like(g)
        elif self.mode == 'one':
            g2 = torch.ones_like(g)
        elif self.mode == 'mean':
            g2 = self.fixed.to(g.device, g.dtype)[modality_idx]
        elif self.mode == 'shuffle':
            b = g.shape[0]
            g2 = torch.as_tensor(self.replay[self.cursor:self.cursor + b], device=g.device, dtype=g.dtype)
            self.cursor += b
        else:
            raise ValueError(self.mode)
        B, K, D = out['delta_selected'].shape
        q_shared = self.adapter.q_shared.unsqueeze(0).expand(B, K, D)
        out = dict(out)
        out['queries'] = q_shared + g2.unsqueeze(-1) * out['delta_selected']
        out['gates'] = g2
        return out

    def take_records(self):
        g = torch.cat([r[0] for r in self.records]).numpy()
        m = torch.cat([r[1] for r in self.records]).numpy()
        self.records = []
        return g, m


def macro_ap(probs, labels):
    return float(np.mean([average_precision_score(labels[:, k], probs[:, k])
                          for k in range(labels.shape[1]) if labels[:, k].sum() > 0]))


def evaluate(model, loader, device, amp, thresholds):
    probs, labels = _collect_predictions(model, loader, device, amp)
    f1 = compute_metrics(probs, labels, thresholds=thresholds)['macro_f1']
    return probs, labels, {'macro_ap': macro_ap(probs, labels), 'macro_f1': float(f1)}


def gate_stats(g, m, delta_norm):
    """g: (N,K) gates, m: (N,) modality ids, delta_norm: (K,M)."""
    st = {}
    for mid, mn in MOD_NAMES.items():
        gm = g[m == mid]
        if len(gm) == 0:
            continue
        mean, sd = gm.mean(0), gm.std(0, ddof=1)
        corr = np.corrcoef(gm.T) if len(gm) > 2 else np.full((g.shape[1],) * 2, np.nan)
        off = corr[~np.eye(len(corr), dtype=bool)]
        st[mn] = {
            'n': int(len(gm)),
            'gate_mean': dict(zip(LESION_NAMES, mean.round(4).tolist())),
            'gate_sd': dict(zip(LESION_NAMES, sd.round(4).tolist())),
            'gate_min': dict(zip(LESION_NAMES, gm.min(0).round(4).tolist())),
            'gate_max': dict(zip(LESION_NAMES, gm.max(0).round(4).tolist())),
            'delta_norm': dict(zip(LESION_NAMES, delta_norm[:, mid].round(4).tolist())),
            'effective_residual_mean': dict(zip(LESION_NAMES, (mean * delta_norm[:, mid]).round(4).tolist())),
            'cross_lesion_corr': np.round(corr, 3).tolist(),
            'cross_lesion_corr_mean_offdiag': float(np.nanmean(off)),
        }
    # share of total gate variance (per lesion) that is between images within a modality
    within, total = [], []
    for k in range(g.shape[1]):
        tot = g[:, k].var()
        win = sum((m == mid).sum() * g[m == mid, k].var() for mid in MOD_NAMES if (m == mid).any()) / len(g)
        within.append(win)
        total.append(tot)
    st['within_modality_variance_share'] = dict(zip(LESION_NAMES, [round(float(w / t), 4) if t > 0 else None
                                                                   for w, t in zip(within, total)]))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62])
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--shuffle-reps', type=int, default=3)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results, rows = {}, []

    for seed in a.seeds:
        cfg = get_config('j5', a.project_root)
        cfg.experiment = f'{cfg.experiment}_wm_s{seed}'
        cfg.num_workers = a.num_workers
        set_seed(cfg.seed)
        out = cfg.output_dir
        if not (out / 'best_model.pth').is_file():
            print(f'skip seed {seed}: {out / "best_model.pth"} not found')
            continue
        thresholds = json.loads((out / 'thresholds.json').read_text())
        _, val_loader, test_loaders = build_dataloaders(cfg)
        model = Q2LLesionModel(cfg, weights_path=a.backbone_weights)
        ck = torch.load(out / 'best_model.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['ema_state_dict'] if 'ema_state_dict' in ck else ck['model_state_dict'])
        del ck
        model = model.to(device).eval()
        adapter = model.decoder.query_adapter
        assert adapter is not None and adapter.mode == 'gated_full', 'not a J5 model'
        ctl = GateControl(adapter)
        delta_norm = adapter.delta_q.detach().float().norm(dim=-1).cpu().numpy()   # (K, M)
        print(f'\n===== J5 seed {seed} =====')

        # 1. tuning-set gates -> lesion-modality means
        ctl.mode = 'record'
        _collect_predictions(model, val_loader, device, cfg.use_amp)
        gv, mv = ctl.take_records()
        means = np.zeros((2, gv.shape[1]), dtype=np.float32)
        for mid in MOD_NAMES:
            means[mid] = gv[mv == mid].mean(0)
        ctl.fixed = torch.as_tensor(means)
        res = {'tuning_gate_stats': gate_stats(gv, mv, delta_norm)}

        # 2. test gates + unchanged predictions
        test_g, test_m = {}, {}
        res['test'] = {}
        ref = np.load(out / 'predictions.npz', allow_pickle=True) if (out / 'predictions.npz').is_file() else None
        for mn, loader in test_loaders.items():
            ctl.mode = 'record'
            probs, labels, met = evaluate(model, loader, device, cfg.use_amp, thresholds)
            test_g[mn], test_m[mn] = ctl.take_records()
            if ref is not None:
                diff = float(np.abs(ref[f'test_{mn}_probs'] - probs).max())
                print(f'{mn}: max |p - predictions.npz| = {diff:.2e}')
            res['test'][mn] = {'none': met}
            print(f'{mn} none    AP {met["macro_ap"]:.4f}  F1 {met["macro_f1"]:.4f}')
        res['test_gate_stats'] = gate_stats(np.concatenate(list(test_g.values())),
                                            np.concatenate(list(test_m.values())), delta_norm)

        # 3. interventions
        for mn, loader in test_loaders.items():
            for mode in ['zero', 'one', 'mean']:
                ctl.mode = mode
                _, _, met = evaluate(model, loader, device, cfg.use_amp, thresholds)
                res['test'][mn][mode] = met
                print(f'{mn} {mode:7s} AP {met["macro_ap"]:.4f}  F1 {met["macro_f1"]:.4f}')
            reps = []
            for r in range(a.shuffle_reps):
                perm = np.random.default_rng(1000 + r).permutation(len(test_g[mn]))
                ctl.mode, ctl.replay, ctl.cursor = 'shuffle', test_g[mn][perm], 0
                _, _, met = evaluate(model, loader, device, cfg.use_amp, thresholds)
                assert ctl.cursor == len(perm), 'loader order/length changed between passes'
                reps.append(met)
            met = {k: float(np.mean([x[k] for x in reps])) for k in reps[0]}
            met['reps'] = reps
            res['test'][mn]['shuffle'] = met
            print(f'{mn} shuffle AP {met["macro_ap"]:.4f}  F1 {met["macro_f1"]:.4f}  (mean of {a.shuffle_reps})')
        ctl.mode = 'none'

        for mn in test_loaders:
            for mode, met in res['test'][mn].items():
                rows.append({'seed': seed, 'modality': mn, 'gates': mode,
                             'macro_ap': round(met['macro_ap'], 4), 'macro_f1': round(met['macro_f1'], 4)})
        results[f'seed_{seed}'] = res
        del model
        torch.cuda.empty_cache()

    root = Path(a.project_root) / 'outputs'
    (root / 'gate_analysis.json').write_text(json.dumps(results, indent=1))
    with open(root / 'gate_analysis_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['seed', 'modality', 'gates', 'macro_ap', 'macro_f1'])
        w.writeheader()
        w.writerows(rows)
    print(f'\nsaved {root / "gate_analysis.json"} and {root / "gate_analysis_summary.csv"}')


if __name__ == '__main__':
    main()
