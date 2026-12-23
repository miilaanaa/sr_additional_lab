# Evaluation: identification accuracy, verification EER / minDCF, uncertainty analysis
#   python eval_uncertainty.py --checkpoint ../data/lab3_unc_uaam14/last.pth
#   python eval_uncertainty.py --baseline ../data/lab3_models/lab3_model_0023.pth

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.realpath(os.path.join(HERE, '..')))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import loadWAV, get_eer, get_dcf
from main import build_lists
from exercises_blank import ResNet
from ResNetBlocks import BasicBlock
from train_uncertainty import build_model
from uncertainty import cosine_score, uncertainty_cosine_score


class Wavs(Dataset):
    def __init__(self, names, root, frames):
        self.names, self.root, self.frames = names, root, frames

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        audio = loadWAV(os.path.join(self.root, self.names[i]), self.frames, evalmode=True, num_eval=1)
        return torch.FloatTensor(audio[0]), self.names[i]


def extract(model, names, root, frames, device, workers, with_cov):
    embs, covs = {}, {}
    loader = DataLoader(Wavs(names, root, frames), batch_size=32, num_workers=workers)

    with torch.no_grad():
        for wav, batch_names in loader:
            out = model(wav.to(device))
            emb, cov = out if with_cov else (out, None)

            for i, name in enumerate(batch_names):
                embs[name] = emb[i].cpu()
                if with_cov:
                    covs[name] = cov[i].cpu()

    return embs, covs


def report(title, scores, labels):
    scores, labels = np.array(scores), np.array(labels)
    eer = get_eer(scores[labels == 1], scores[labels == 0])[0]
    dcf = get_dcf(scores[labels == 1], scores[labels == 0], P_target=0.01)[0]
    dcf = min(dcf, 1.0)  # normalised minDCF of a reject-all system is 1; ecdf() of common/ drops this point
    print('  %-20s EER %6.3f%% | minDCF(0.01) %.4f' % (title, eer, dcf))


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint')
    group.add_argument('--baseline')
    p.add_argument('--data-root', default=os.path.join(HERE, '..', 'data'))
    p.add_argument('--frames', type=int, nargs='+', default=[1000, 300])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint or args.baseline, map_location='cpu', weights_only=False)
    train_list, _, test_list = build_lists(args.data_root)
    unc = args.checkpoint is not None

    if unc:
        speakers = ckpt['speakers']
        model = build_model()
        model.load_state_dict(ckpt['model'])
        classes = ckpt['loss']['weight']
        print('uncertainty model, loss %s, epoch %d' % (ckpt['mode'], ckpt['epoch']))
    else:
        speakers = sorted(set(x.split()[0] for x in train_list))
        model = ResNet(BasicBlock, layers=[3, 4, 6, 3], activation=nn.ReLU, num_filters=[32, 64, 128, 256],
                       nOut=512, encoder_type='SP', n_mels=40, log_input=True)
        model.load_state_dict({k[len('__S__.'):]: v for k, v in ckpt['model'].items() if k.startswith('__S__.')})
        classes = ckpt['model']['__L__.weight']
        print('baseline lab3 model, epoch %d' % ckpt['num_epoch'])

    model.to(device).eval()
    classes = F.normalize(classes, dim=1)

    with open(os.path.join(args.data_root, 'voxceleb1_test', 'veri_test2.txt')) as f:
        trials = [line.split() for line in f if line.strip()]

    ident = [x.split() for x in test_list if x.split()[0] in speakers]
    veri_names = sorted(set(name for t in trials for name in t[1:]))

    for frames in args.frames:
        print('frames %d' % frames)

        embs, _ = extract(model, [x[1] for x in ident], os.path.join(args.data_root, 'voxceleb1_dev', 'wav'),
                          frames, device, args.workers, unc)
        hits = [speakers[int((classes @ F.normalize(embs[path], dim=0)).argmax())] == spk for spk, path in ident]
        print('  identification       accuracy %.2f%%' % (100*np.mean(hits)))

        embs, covs = extract(model, veri_names, os.path.join(args.data_root, 'voxceleb1_test', 'wav'),
                             frames, device, args.workers, unc)
        labels = [int(t[0]) for t in trials]
        cos = [cosine_score(embs[a], embs[b]) for _, a, b in trials]
        report('cosine', cos, labels)

        if not unc:
            continue

        report('uncertainty cosine', [uncertainty_cosine_score(embs[a], embs[b], covs[a], covs[b])
                                      for _, a, b in trials], labels)

        # Fig. 3: uncertainty of an utterance vs how well it separates target and non-target trials
        per_utt = {name: ([], []) for name in veri_names}
        for label, score, (_, a, b) in zip(labels, cos, trials):
            per_utt[a][label].append(score)
            per_utt[b][label].append(score)

        used = [n for n in veri_names if per_utt[n][0] and per_utt[n][1]]
        u = [float(covs[n].sum()) for n in used]
        q = [np.mean(per_utt[n][1]) - np.mean(per_utt[n][0]) for n in used]
        if len(used) > 1:
            print('  Pearson r (uncertainty, quality) %.3f' % np.corrcoef(u, q)[0, 1])


if __name__ == '__main__':
    main()
