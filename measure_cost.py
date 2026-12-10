"""Measure parameters, checkpoint size, inference latency and peak GPU memory.

Run ONLY while no training uses the GPU (about 5 minutes in total):
  python measure_cost.py --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

For each configuration (A, J0, J1, J5, P0, P1) it builds the model exactly as in
training (weights do not affect speed), then times single-image and batch-16
inference at 512x512 with the same mixed precision as evaluation:
  - 20 warm-up passes, then 100 timed passes (torch.cuda.synchronize around each)
  - median and 90th-percentile latency per image
  - peak allocated GPU memory during inference
  - total parameters and the size of the saved best_model.pth (if present)
Writes outputs/cost_measurements.csv.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import get_config      # noqa: E402
from src.model import Q2LLesionModel   # noqa: E402

CONFIGS = [('a', 'exp_a_cfp'), ('j0', 'exp_j0_wm_s42'), ('j1', 'exp_j1_wm_s42'),
           ('j5', 'exp_j5_wm_s42'), ('p0', 'exp_p0_wm_s42'), ('p1', 'exp_p1_wm_s42')]


@torch.no_grad()
def time_model(model, device, batch, amp, warmup=20, iters=100):
    x = torch.randn(batch, 3, 512, 512, device=device)
    m = torch.zeros(batch, dtype=torch.long, device=device)
    for _ in range(warmup):
        with torch.amp.autocast(device_type='cuda', enabled=amp):
            model(x, m)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type='cuda', enabled=amp):
            model(x, m)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000 / batch)
    return float(np.median(ts)), float(np.percentile(ts, 90)), torch.cuda.max_memory_allocated() / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--project-root', default='.')
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit('CUDA not available')
    device = torch.device('cuda')
    print(torch.cuda.get_device_name(0))
    rows = []
    for exp, folder in CONFIGS:
        cfg = get_config(exp, a.project_root)
        model = Q2LLesionModel(cfg, weights_path=a.backbone_weights).to(device).eval()
        n_total = sum(p.numel() for p in model.parameters())
        n_head = sum(p.numel() for p in model.decoder.parameters())
        ck = Path(a.project_root) / 'outputs' / folder / 'best_model.pth'
        ck_mb = round(ck.stat().st_size / 2**20, 1) if ck.is_file() else ''
        row = {'config': exp.upper(), 'params_total': n_total, 'params_head_or_decoder': n_head,
               'checkpoint_MB': ck_mb}
        for bs in (1, 16):
            med, p90, mem = time_model(model, device, bs, getattr(cfg, 'use_amp', True))
            row[f'ms_per_image_bs{bs}_median'] = round(med, 2)
            row[f'ms_per_image_bs{bs}_p90'] = round(p90, 2)
            row[f'peak_mem_MB_bs{bs}'] = round(mem, 0)
        print(row)
        rows.append(row)
        del model
        torch.cuda.empty_cache()
    out = Path(a.project_root) / 'outputs' / 'cost_measurements.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
