# Training of the uncertainty-aware model (modified laboratory work 3)

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.realpath(os.path.join(HERE, '..')))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from main import build_lists
from exercises_blank import train_dataset_loader, ResNet
from ResNetBlocks import BasicBlock
from uncertainty import UncertaintyModel, UncertaintyAAMSoftmax, MODES


def build_model(n_out=512):
    backbone = ResNet(BasicBlock, layers=[3, 4, 6, 3], activation=nn.ReLU, num_filters=[32, 64, 128, 256],
                      nOut=n_out, encoder_type='SP', n_mels=40, log_input=True)
    return UncertaintyModel(backbone, n_out=n_out)


def load_backbone(model, path):
    # warm start: convolutional weights from the baseline checkpoint of lab 3
    state = torch.load(path, map_location='cpu', weights_only=False)['model']
    weights = {k[len('__S__.'):]: v for k, v in state.items() if k.startswith('__S__.')}
    weights = {k: v for k, v in weights.items() if k.split('.')[0] in ('conv1', 'bn1', 'layer1', 'layer2',
                                                                       'layer3', 'layer4')}
    result = model.backbone.load_state_dict(weights, strict=False)
    assert weights and not result.unexpected_keys, 'no backbone weights in %s' % path
    print('backbone loaded from %s (%d tensors)' % (path, len(weights)))


def margin_at(step, total, target):
    # zero margin at the beginning, then linear growth (20/150 and 40/150 of training in the paper)
    start, end = 20/150*total, 40/150*total
    return target*min(1.0, max(0.0, (step - start)/(end - start)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default=os.path.join(HERE, '..', 'data'))
    p.add_argument('--model-dir', default='')
    p.add_argument('--loss', default='uaam14', choices=list(MODES))
    p.add_argument('--init', default='', help='baseline lab3 checkpoint for the backbone')
    p.add_argument('--resume', default='')
    p.add_argument('--augment', action='store_true')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-frames', type=int, default=200)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--margin', type=float, default=0.2)
    p.add_argument('--lam', type=float, default=None)
    p.add_argument('--limit-speakers', type=int, default=0, help='debug only')
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_dir = args.model_dir or os.path.join(args.data_root, 'lab3_unc_' + args.loss)
    os.makedirs(model_dir, exist_ok=True)

    train_list = build_lists(args.data_root)[0]
    speakers = sorted(set(x.split()[0] for x in train_list))

    if args.limit_speakers:
        speakers = speakers[:args.limit_speakers]
        train_list = [x for x in train_list if x.split()[0] in speakers]

    dataset = train_dataset_loader(train_list, max_frames=args.max_frames,
                                   train_path=os.path.join(args.data_root, 'voxceleb1_dev', 'wav'),
                                   augment=args.augment,
                                   musan_path=os.path.join(args.data_root, 'musan_split'),
                                   rir_path=os.path.join(args.data_root, 'RIRS_NOISES', 'simulated_rirs'))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=device.type == 'cuda')

    model = build_model()
    if args.init:
        load_backbone(model, args.init)
    model.to(device)
    loss_fn = UncertaintyAAMSoftmax(512, len(speakers), mode=args.loss, margin=args.margin, lam=args.lam).to(device)

    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    total = args.epochs*len(loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total, pct_start=0.3,
                                                    cycle_momentum=False, div_factor=20, final_div_factor=10000)
    start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        assert ckpt['scheduler']['total_steps'] == total and ckpt['mode'] == args.loss, \
            'resume with the same --loss, --epochs and --batch-size as in the interrupted run'
        model.load_state_dict(ckpt['model'])
        loss_fn.load_state_dict(ckpt['loss'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start = ckpt['epoch'] + 1

    print('device %s, loss %s, lambda %.2f, speakers %d, items %d' %
          (device, args.loss, loss_fn.lam, len(speakers), len(train_list)))

    for epoch in range(start, args.epochs):
        model.train()
        t0, sums, count, skipped = time.time(), torch.zeros(4), 0, 0

        for i, (wav, label) in enumerate(loader):
            wav = wav.reshape(-1, wav.size(-1)).to(device)
            label = label.to(device)
            loss_fn.margin = margin_at(epoch*len(loader) + i, total, args.margin)

            optimizer.zero_grad()
            emb, cov = model(wav)
            loss, acc, su = loss_fn(emb, cov, label)

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()
                sums += torch.tensor([loss.item(), acc.item(), su.item(), cov.detach().sum(1).mean().item()])
                count += 1
            else:
                skipped += 1

            scheduler.step()

        assert count, 'every batch gave a non-finite loss'
        mean = sums/count
        print('epoch %02d | %.1f min | loss %.3f | acc %.2f%% | s_u %.3f | uncertainty %.2f | margin %.2f | skipped %d'
              % (epoch, (time.time() - t0)/60, mean[0], mean[1], mean[2], mean[3], loss_fn.margin, skipped),
              flush=True)

        torch.save({'model': model.state_dict(), 'loss': loss_fn.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'epoch': epoch, 'speakers': speakers, 'mode': args.loss},
                   os.path.join(model_dir, 'last.pth'))


if __name__ == '__main__':
    main()
