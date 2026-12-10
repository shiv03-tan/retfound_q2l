"""Add a --train-seed option to train.py for repeated training runs.

With --train-seed S:
  * the train/validation split still uses seed 42 (unchanged, same images),
  * model initialization, augmentation and the modality-balanced batch order
    use seed S,
  * outputs go to a new folder, e.g. outputs/exp_j1_s52, so earlier runs are
    never overwritten.
Without --train-seed, train.py behaves exactly as before.
A backup is kept as train.py.before_seed_patch.

  python patch_train_seed.py
"""
import shutil
import sys
from pathlib import Path

p = Path('train.py')
if not p.is_file():
    sys.exit('Run this from the retfound_q2l folder (train.py not found).')
s = p.read_text(encoding='utf-8')
if '--train-seed' in s:
    sys.exit('Already patched.')

edits = [
    # 1. CLI option
    ('    args = parser.parse_args()\n\n    # ── Config ──',
     '    parser.add_argument(\n'
     '        "--train-seed", type=int, default=None,\n'
     '        help="Training seed (init, augmentation, batch order). Split stays at seed 42. "\n'
     '             "Outputs go to outputs/<experiment>_s<seed>.",\n'
     '    )\n'
     '    args = parser.parse_args()\n\n    # ── Config ──'),
    # 2. separate output folder
    ('    cfg = get_config(args.experiment, args.project_root)\n',
     '    cfg = get_config(args.experiment, args.project_root)\n'
     '    if args.train_seed is not None:\n'
     '        cfg.experiment = f"{cfg.experiment}_s{args.train_seed}"\n'),
    # 3. reseed after the split is built, before the model is created
    ('    train_loader, val_loader, test_loaders = build_dataloaders(cfg)\n',
     '    train_loader, val_loader, test_loaders = build_dataloaders(cfg)\n'
     '    if args.train_seed is not None:\n'
     '        # split above used cfg.seed (42); everything after uses the training seed\n'
     '        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "seed"):\n'
     '            train_loader.sampler.seed = args.train_seed\n'
     '        set_seed(args.train_seed)\n'
     '        (cfg.output_dir / "train_seed.txt").write_text(\n'
     '            f"train_seed={args.train_seed}\\nsplit_seed={cfg.seed}\\n")\n'
     '        logger.info(f"  Training seed: {args.train_seed} (split seed: {cfg.seed})")\n'),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit(f'Could not find this part of train.py exactly once; nothing changed:\n{old[:70]}')
    s = s.replace(old, new)
shutil.copyfile(p, 'train.py.before_seed_patch')
p.write_text(s, encoding='utf-8')
print('Patched train.py. Backup: train.py.before_seed_patch')
