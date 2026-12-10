"""Offset interventions for the trained CMQC models (configuration D).

CMQC adds one learned offset per modality (delta_CFP, delta_UWF) to all seven
lesion queries. This script changes those two offsets AFTER training (no
retraining, thresholds untouched) and re-runs both MMRDR test sets:

  original : unchanged (checked against predictions.npz)
  zero     : both offsets set to zero            (no modality signal at all)
  swap     : CFP images get delta_UWF and UWF images get delta_CFP
  mean     : both offsets replaced by their mean (same signal for both devices)
  all_cfp  : both modalities get delta_CFP
  all_uwf  : both modalities get delta_UWF

Run from C:\\Research\\retfound_q2l in the (mmrdr) environment, ONLY while no
training uses the GPU (about 30-45 minutes for three seeds):

  python cmqc_offset_test.py --seeds 42 52 62 --backbone-weights C:/Research/retfound_q2l/weights/RETFound_mae_meh.pth

It only SAVES predicted probabilities, one file per seed:
  outputs/cmqc_offset/exp_d_cmqc_wm_s<seed>.npz
with keys '<variant>_<cfp|uwf>_probs' and '<cfp|uwf>_labels'.
Send me those files and the printed log. All metrics are computed afterwards.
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


def find_offset(model, d_model):
    """Locate the (2, d) modality-offset tensor of the CMQC decoder."""
    shaped = [(n, p) for n, p in model.named_parameters() if tuple(p.shape) == (2, d_model)]
    named = [(n, p) for n, p in shaped if 'modal' in n.lower()]
    cands = named if len(named) == 1 else shaped
    if len(cands) != 1:
        print('Could not identify the modality offset uniquely. Parameters of shape (2, %d):' % d_model)
        for n, _ in shaped:
            print('   ', n)
        print('Parameters whose name contains "modal":')
        for n, p in model.named_parameters():
            if 'modal' in n.lower():
                print('   ', n, tuple(p.shape))
        sys.exit('Send me this list; nothing was saved.')
    return cands[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62])
    ap.add_argument('--project-root', default='.')
    ap.add_argument('--backbone-weights', required=True)
    ap.add_argument('--num-workers', type=int, default=4)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit('CUDA is not available - run "conda activate mmrdr" first.')
    device = torch.device('cuda')
    out_dir = Path(a.project_root) / 'outputs' / 'cmqc_offset'
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in a.seeds:
        cfg = get_config('d', a.project_root)
        cfg.experiment = f'{cfg.experiment}_wm_s{seed}'
        cfg.num_workers = a.num_workers
        ck_path = Path(cfg.output_dir) / 'best_model.pth'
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

        name, off = find_offset(model, 1024)
        d0 = off.data.clone()                      # row 0 / row 1 = the two modalities
        print(f'\n===== {cfg.experiment} =====')
        print(f'  offset parameter: {name} {tuple(d0.shape)}; norms {d0[0].norm():.4f} {d0[1].norm():.4f}; '
              f'cosine {torch.nn.functional.cosine_similarity(d0[0], d0[1], dim=0):.4f}')
        variants = {
            'original': d0,
            'zero': torch.zeros_like(d0),
            'swap': d0.flip(0),
            'mean': d0.mean(0, keepdim=True).expand_as(d0).clone(),
            'all_cfp': d0[0:1].expand_as(d0).clone(),
            'all_uwf': d0[1:2].expand_as(d0).clone(),
        }
        ref_file = Path(cfg.output_dir) / 'predictions.npz'
        ref = np.load(ref_file, allow_pickle=True) if ref_file.is_file() else None
        saved = {'offset': d0.cpu().numpy(), 'offset_name': np.array(name)}
        for vname, val in variants.items():
            off.data.copy_(val)
            for mn, loader in test_loaders.items():
                probs, labels = _collect_predictions(model, loader, device, cfg.use_amp)
                saved[f'{vname}_{mn}_probs'] = np.asarray(probs, dtype=np.float32)
                saved[f'{mn}_labels'] = np.asarray(labels, dtype=np.uint8)
                if vname == 'original' and ref is not None:
                    diff = float(np.abs(ref[f'test_{mn}_probs'].astype(np.float32) - saved[f'original_{mn}_probs']).max())
                    print(f'  check {mn}: max |p - predictions.npz| = {diff:.2e}')
            print(f'  {vname}: done')
        off.data.copy_(d0)
        np.savez_compressed(out_dir / f'{cfg.experiment}.npz', **saved)
        print(f'  saved {out_dir / (cfg.experiment + ".npz")}')
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
