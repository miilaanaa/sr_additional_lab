import argparse
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.realpath(os.path.join(HERE, '..')))

from torch.utils.data import DataLoader
from common import test_dataset_loader, get_eer
from train_uncertainty import build_model

LAB4_EER = 4.043


def extract_embeddings(model, loader, device):
    """Извлекает эмбеддинги и ковариации для всех файлов."""
    embs, covs = {}, {}
    model.eval()
    with torch.no_grad():
        for wav, name in loader:
            out = model(wav[0].to(device))
            if isinstance(out, tuple):
                # Усредняем по кропам (num_eval=5)
                mean_emb = out[0].mean(dim=0).cpu().numpy()
                mean_cov = out[1].mean(dim=0).cpu().numpy()
            else:
                mean_emb = out.mean(dim=0).cpu().numpy()
                mean_cov = np.zeros_like(mean_emb)
            
            embs[name[0]] = mean_emb
            covs[name[0]] = mean_cov
    return embs, covs


def compute_cosine_scores(embs, trials):
    """Вычисляет косинусные расстояния для триалов."""
    scores, labels = [], []
    for line in trials:
        parts = line.strip().split()
        if len(parts) == 5:
            # Формат: spk1 file1 spk2 file2 label
            f1, f2, label = parts[1], parts[3], int(parts[4])
        elif len(parts) == 3:
            f1, f2, label = parts[0], parts[1], int(parts[2])
        else:
            continue
            
        e1, e2 = embs.get(f1), embs.get(f2)
        if e1 is not None and e2 is not None:
            norm1 = np.linalg.norm(e1)
            norm2 = np.linalg.norm(e2)
            cos_sim = np.dot(e1, e2) / (norm1 * norm2 + 1e-8)
            scores.append(cos_sim)
            labels.append(label)
    return np.array(scores), np.array(labels)


def compute_ua_scores(embs, covs, trials):
    """Uncertainty-aware cosine score (формула 17 из статьи)."""
    scores, labels = [], []
    for line in trials:
        parts = line.strip().split()
        if len(parts) == 5:
            f1, f2, label = parts[1], parts[3], int(parts[4])
        elif len(parts) == 3:
            f1, f2, label = parts[0], parts[1], int(parts[2])
        else:
            continue
            
        e1, c1 = embs.get(f1), covs.get(f1)
        e2, c2 = embs.get(f2), covs.get(f2)
        
        if e1 is not None and e2 is not None:
            # Нормализация с учётом неопределённости: w = e / sqrt(sum(e^2/(1+c)))
            w1 = e1 / np.sqrt(np.sum(e1**2 / (1 + c1)) + 1e-12)
            w2 = e2 / np.sqrt(np.sum(e2**2 / (1 + c2)) + 1e-12)
            ua_score = np.dot(w1, w2)
            scores.append(ua_score)
            labels.append(label)
    return np.array(scores), np.array(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default=os.path.join(HERE, '..', 'data'))
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = os.path.join(args.data_root, 'voxceleb1_test')

    # Чтение протокола
    with open(os.path.join(root, 'veri_test2.txt')) as f:
        trials = [line.strip() for line in f if line.strip()]

    # Сбор уникальных файлов
    all_files = set()
    for line in trials:
        parts = line.split()
        if len(parts) == 5:
            all_files.add(parts[1])
            all_files.add(parts[3])
    
    names = sorted(all_files)
    print(f"Trials: {len(trials)}, Unique files: {len(names)}")

    # Загрузка модели и извлечение эмбеддингов
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = build_model()
    model.load_state_dict(ckpt['model'])
    
    loader = DataLoader(
        test_dataset_loader(names, '', eval_frames=200, num_eval=5),
        batch_size=1, num_workers=args.workers
    )
    
    embs, covs = extract_embeddings(model.to(device), loader, device)
    print(f"Extracted: {len(embs)} embeddings, {len(covs)} covariances")

    # Оценка EER
    tar_imp_func = lambda s, l: get_eer(s[l==1], s[l==0])[0]

    # 1. Обычный косинус
    cos_scores, cos_labels = compute_cosine_scores(embs, trials)
    eer_cos = tar_imp_func(cos_scores, cos_labels)
    print(f'\nBaseline Cosine Score:  EER = {eer_cos:.3f}% | vs Lab4: {eer_cos - LAB4_EER:+.3f}')

    # 2. Uncertainty-aware (формула 17)
    ua_scores, ua_labels = compute_ua_scores(embs, covs, trials)
    eer_ua = tar_imp_func(ua_scores, ua_labels)
    print(f'UAAM Cosine Score (eq.17): EER = {eer_ua:.3f}% | vs Lab4: {eer_ua - LAB4_EER:+.3f}')


if __name__ == '__main__':
    main()
