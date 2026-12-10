"""Paired bootstrap comparison of experiments on the same test images.

  python bootstrap_compare.py --pairs j1:j0 j5:j0 j1:j5 c:j0 --n 10000

Each experiment needs outputs/<exp>/predictions.npz (from save_predictions.py).
Folder names: a->exp_a_cfp, b->exp_b_uwf, c->exp_c_joint, jX->exp_jX.
For each pair A:B and each modality present in both, test images are resampled
with replacement; macro-F1 of each model is recomputed at its own fixed
validation-selected thresholds; the mean difference A-B, its 95% percentile
interval, and a two-sided bootstrap p-value are reported, then Holm-adjusted
across all comparisons in the run. Macro AUPRC differences are reported too.

Resampling is over images. MMRDR does not provide patient identifiers in the
CSV used here, so patient-clustered resampling for UWF is not possible.
Results are written to outputs/bootstrap_results.json and .csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

FOLDERS = {'a': 'exp_a_cfp', 'b': 'exp_b_uwf', 'c': 'exp_c_joint'}


def folder(e):
    return FOLDERS.get(e, f'exp_{e}')


def load(root, e):
    p = root / 'outputs' / folder(e) / 'predictions.npz'
    if not p.is_file():
        sys.exit(f'missing {p}; run save_predictions.py --experiment {e} first')
    return np.load(p, allow_pickle=True)


def macro_f1_batch(preds, labels, idx):
    """preds/labels (N,C) bool; idx (B,N) resample indices -> (B,) macro-F1 (zero_division=0)."""
    P, L = preds[idx], labels[idx]                     # (B,N,C)
    tp = (P & L).sum(1); fp = (P & ~L).sum(1); fn = (~P & L).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return f1.mean(1)


def macro_ap(probs, labels):
    v = [average_precision_score(labels[:, j], probs[:, j]) for j in range(labels.shape[1])
         if 0 < labels[:, j].sum() < len(labels)]
    return float(np.mean(v))


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i])); adj[i] = run
    return adj


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', nargs='+', required=True, help='A:B, difference is A minus B')
    p.add_argument('--n', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--project-root', default='.')
    a = p.parse_args()
    root = Path(a.project_root)
    rng = np.random.default_rng(a.seed)
    rows = []
    for pair in a.pairs:
        ea, eb = pair.split(':')
        A, B = load(root, ea), load(root, eb)
        for m in ('cfp', 'uwf'):
            ka = f'test_{m}_probs'
            if ka not in A or ka not in B:
                continue
            ia, ib = A[f'test_{m}_images'], B[f'test_{m}_images']
            if len(ia) != len(ib) or not (ia == ib).all():
                sys.exit(f'{pair} {m}: test images differ in order or content; cannot pair')
            la, lb = A[f'test_{m}_labels'].astype(bool), B[f'test_{m}_labels'].astype(bool)
            if not (la == lb).all():
                sys.exit(f'{pair} {m}: labels differ')
            pa = A[f'test_{m}_probs'] >= A['thresholds'][None, :]
            pb = B[f'test_{m}_probs'] >= B['thresholds'][None, :]
            n = len(la); full = np.arange(n)[None, :]
            fa, fb = macro_f1_batch(pa, la, full)[0], macro_f1_batch(pb, la, full)[0]
            diffs = []
            for start in range(0, a.n, 500):
                idx = rng.integers(0, n, size=(min(500, a.n - start), n))
                diffs.append(macro_f1_batch(pa, la, idx) - macro_f1_batch(pb, la, idx))
            d = np.concatenate(diffs)
            pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            rows.append({'A': ea, 'B': eb, 'modality': m, 'n_images': n,
                         'F1_A': round(float(fa), 4), 'F1_B': round(float(fb), 4),
                         'diff': round(float(fa - fb), 4),
                         'ci_low': round(float(np.percentile(d, 2.5)), 4),
                         'ci_high': round(float(np.percentile(d, 97.5)), 4),
                         'p': round(float(pval), 4),
                         'macroAP_A': round(macro_ap(A[ka], la), 4),
                         'macroAP_B': round(macro_ap(B[ka], la), 4)})
    if not rows:
        sys.exit('no comparable modality found')
    adj = holm(np.array([r['p'] for r in rows]))
    for r, q in zip(rows, adj):
        r['p_holm'] = round(float(q), 4)
    print(f"{'pair':10s} {'mod':4s} {'F1 A':>7s} {'F1 B':>7s} {'diff':>8s} {'95% CI':>19s} {'p':>7s} {'p_holm':>7s} {'AP A':>7s} {'AP B':>7s}")
    for r in rows:
        print(f"{r['A']+'-'+r['B']:10s} {r['modality']:4s} {r['F1_A']:7.4f} {r['F1_B']:7.4f} {r['diff']:+8.4f} "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['p']:7.4f} {r['p_holm']:7.4f} {r['macroAP_A']:7.4f} {r['macroAP_B']:7.4f}")
    out = root / 'outputs' / 'bootstrap_results'
    out.with_suffix('.json').write_text(json.dumps({'n_resamples': a.n, 'seed': a.seed, 'resampling': 'image-level, paired', 'rows': rows}, indent=2))
    with out.with_suffix('.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'saved {out}.json and .csv')


if __name__ == '__main__':
    main()
