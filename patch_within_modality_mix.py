"""Add a --mix-within-modality option to train.py.

Problem it fixes: CutMix/MixUp pair each image with a random image from the
same batch. Batches are about half CFP and half UWF, so many mixed images
were a CFP-UWF blend that still carried one modality id. With this option,
CFP images are mixed only with CFP images and UWF only with UWF.

With --mix-within-modality:
  * mixing partners are drawn within the same modality,
  * outputs go to outputs/<experiment>_wm (or <experiment>_wm_s<seed> with
    --train-seed), so the earlier runs are never overwritten.
Without the option, training is exactly as before.
Backups: train.py.before_wm_patch and src/dataset.py.before_wm_patch.

  python patch_within_modality_mix.py
"""
import shutil
import sys
from pathlib import Path

tp, dp = Path('train.py'), Path('src/dataset.py')
if not tp.is_file() or not dp.is_file():
    sys.exit('Run this from the retfound_q2l folder (train.py or src/dataset.py not found).')
t, d = tp.read_text(encoding='utf-8'), dp.read_text(encoding='utf-8')
if '--mix-within-modality' in t:
    sys.exit('Already patched.')

helper = '''def _mix_partner_index(batch_size, device, group=None):
    """Random mixing partner for each image; within the same group if given."""
    if group is None:
        return torch.randperm(batch_size, device=device)
    index = torch.arange(batch_size, device=device)
    for g in torch.unique(group):
        pos = torch.nonzero(group == g, as_tuple=False).flatten()
        index[pos] = pos[torch.randperm(pos.numel(), device=device)]
    return index


def apply_cutmix(images, labels, alpha=1.0, group=None):'''

d_edits = [
    ('def apply_cutmix(images, labels, alpha=1.0):', helper),
    ('def apply_mixup(images, labels, alpha=0.8):',
     'def apply_mixup(images, labels, alpha=0.8, group=None):'),
]
for old, new in d_edits:
    if d.count(old) != 1:
        sys.exit(f'Could not find this part of src/dataset.py exactly once; nothing changed:\n{old}')
    d = d.replace(old, new)
old_perm = '    index = torch.randperm(batch_size, device=images.device)\n'
if d.count(old_perm) != 2:
    sys.exit('Expected two randperm lines in src/dataset.py; nothing changed.')
d = d.replace(old_perm, '    index = _mix_partner_index(batch_size, images.device, group)\n')

t_edits = [
    ('    args = parser.parse_args()\n',
     '    parser.add_argument(\n'
     '        "--mix-within-modality", action="store_true",\n'
     '        help="CutMix/MixUp pair CFP only with CFP and UWF only with UWF. "\n'
     '             "Outputs go to outputs/<experiment>_wm[_s<seed>].",\n'
     '    )\n'
     '    args = parser.parse_args()\n'),
    ('    cfg = get_config(args.experiment, args.project_root)\n',
     '    cfg = get_config(args.experiment, args.project_root)\n'
     '    cfg.mix_within_modality = bool(args.mix_within_modality)\n'
     '    if cfg.mix_within_modality:\n'
     '        cfg.experiment = f"{cfg.experiment}_wm"\n'),
    ('                    images, labels = apply_cutmix(\n'
     '                        images, labels, alpha=cfg.cutmix_alpha\n',
     '                    images, labels = apply_cutmix(\n'
     '                        images, labels, alpha=cfg.cutmix_alpha,\n'
     '                        group=mod_ids if getattr(cfg, "mix_within_modality", False) else None,\n'),
    ('                    images, labels = apply_mixup(\n'
     '                        images, labels, alpha=cfg.mixup_alpha\n',
     '                    images, labels = apply_mixup(\n'
     '                        images, labels, alpha=cfg.mixup_alpha,\n'
     '                        group=mod_ids if getattr(cfg, "mix_within_modality", False) else None,\n'),
    ('        logger.info(f"  Augmentation: {\' + \'.join(aug_str)} @ p={cfg.augmix_prob}")\n',
     '        logger.info(f"  Augmentation: {\' + \'.join(aug_str)} @ p={cfg.augmix_prob}")\n'
     '        logger.info("  Mixing partners: "\n'
     '                    + ("same modality only" if getattr(cfg, "mix_within_modality", False)\n'
     '                       else "any image in the batch (CFP and UWF can be mixed)"))\n'),
]
for old, new in t_edits:
    if t.count(old) != 1:
        sys.exit(f'Could not find this part of train.py exactly once; nothing changed:\n{old[:80]}')
    t = t.replace(old, new)

shutil.copyfile(tp, 'train.py.before_wm_patch')
shutil.copyfile(dp, 'src/dataset.py.before_wm_patch')
tp.write_text(t, encoding='utf-8')
dp.write_text(d, encoding='utf-8')
print('Patched train.py and src/dataset.py.')
print('Backups: train.py.before_wm_patch, src/dataset.py.before_wm_patch')
