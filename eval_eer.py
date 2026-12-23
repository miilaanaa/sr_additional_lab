# EER on VoxCeleb1 test with the protocol of lab 4 (veri_test2.txt, 5 crops of 200 frames),
# for the lab 3 baseline and for uncertainty-aware models.
#   python eval_eer.py --baseline ../data/lab3_models/lab3_model_0023.pth \
#                      --checkpoint ../data/lab3_unc_aam/last.pth ../data/lab3_unc_uaam14/last.pth

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.realpath(os.path.join(HERE, '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import test_dataset_loader, compute_scores, get_eer
from exercises_blank import ResNet
from ResNetBlocks import BasicBlock
from train_uncertainty import build_model

LAB4_EER = 4.043  # value reported in lab 4


def eer(scores, labels):
    tar = [s for s, l in zip(scores, labels) if l == 1]
    imp = [s for s, l in zip(scores, labels) if l == 0]
    return get_eer(np.array(tar), np.array(imp))[0]


def extract(model, loader, device):
    embs, covs = {}, {}
    model.eval()
    with torch.no_grad():
        for wav, name in loader:
            out = model(wav[0].to(device))           # 5 crops of one utterance
            if isinstance(out, tuple):
                embs[name[0]], covs[name[0]] = out[0].cpu(), out[1].cpu()
            else:
                embs[name[0]] = out.cpu()
    return embs, covs


def uncertainty_scores(embs, covs, trials):
    # eq. (17) for all 5x5 pairs of crops, then the mean
    unit = {n: e/(e**2/(1 + covs[n])).sum(dim=1, keepdim=True).sqrt() for n, e in embs.items()}
    return [float((unit[a] @ unit[b].T).mean()) for _, a, b in (t.split() for t in trials)]


def show(name, value):
    print('%-45s EER %6.3f%% | change vs lab 4: %+.3f points' % (name, value, value - LAB4_EER))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default=os.path.join(HERE, '..', 'data'))
    p.add_argument('--baseline', required=True)
    p.add_argument('--checkpoint', nargs='*', default=[])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = os.path.join(args.data_root, 'voxceleb1_test')

    with open(os.path.join(root, 'veri_test2.txt')) as f:
        trials = [line.strip() for line in f if line.strip()]
    names = sorted(set(n for t in trials for n in t.split()[1:]))
    loader = DataLoader(test_dataset_loader(names, os.path.join(root, 'wav'), eval_frames=200, num_eval=5),
                        batch_size=1, num_workers=args.workers)
    print('trials %d, utterances %d' % (len(trials), len(names)))

    # baseline: exactly as in lab 4
    state = torch.load(args.baseline, map_location='cpu', weights_only=False)['model']
    model = ResNet(BasicBlock, layers=[3, 4, 6, 3], activation=nn.ReLU, num_filters=[32, 64, 128, 256],
                   nOut=512, encoder_type='SP', n_mels=40, log_input=True)
    model.load_state_dict({k[len('__S__.'):]: v for k, v in state.items() if k.startswith('__S__.')})
    embs, _ = extract(model.to(device), loader, device)
    scores, labels, _ = compute_scores(embs, trials)
    show('baseline (lab 3 model)', eer(scores, labels))

    for path in args.checkpoint:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        model = build_model()
        model.load_state_dict(ckpt['model'])
        embs, covs = extract(model.to(device), loader, device)

        scores, labels, _ = compute_scores(embs, trials)
        show('%s, distance as in lab 4' % ckpt['mode'], eer(scores, labels))
        if ckpt['mode'] != 'aam':
            show('%s, uncertainty cosine' % ckpt['mode'], eer(uncertainty_scores(embs, covs, trials), labels))


if __name__ == '__main__':
    main()
