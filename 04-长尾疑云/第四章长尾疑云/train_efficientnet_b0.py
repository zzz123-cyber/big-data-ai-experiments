"""ImageNet-pretrained EfficientNet-B0 experiment, reconstructed from chat."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from train_resnet18 import ImageDataset, get_transform, seed_everything, validate, predict_tta, quota_decode

def train_epoch(model, loader, optimizer, loss_fn, scaler, device):
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d): module.eval()
    total = 0.0; n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=device.type == 'cuda'):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        total += loss.item()*len(y); n += len(y)
    return total/n

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data'); p.add_argument('--output', default='v2_efficientnet')
    p.add_argument('--folds', type=int, default=5); p.add_argument('--epochs', type=int, default=18)
    p.add_argument('--warmup', type=int, default=3); p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=64); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=2026); a = p.parse_args()
    if a.top_k < 1 or a.epochs < 1 or a.warmup < 0: p.error('Invalid epoch or top-k value')
    seed_everything(a.seed)
    data, out = Path(a.data), Path(a.output); out.mkdir(parents=True, exist_ok=True)
    train, template = pd.read_csv(data/'train.csv'), pd.read_csv(data/'sample_submission.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); pin = device.type == 'cuda'
    if pin: torch.backends.cudnn.benchmark = True
    print('device:', device, 'arch: efficientnet_b0')
    test_loader = DataLoader(ImageDataset(data/'test', template, get_transform(), False), batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=pin)
    oof = np.zeros((len(train), 10), np.float32); test = np.zeros((len(template), 10), np.float32)
    splitter = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    for fold, (ti, vi) in enumerate(splitter.split(train, train['label']), 1):
        print(f'\n========== Fold {fold}/{a.folds} =========='); seed_everything(a.seed + fold)
        tr, va = train.iloc[ti].reset_index(drop=True), train.iloc[vi].reset_index(drop=True)
        y = tr['label'].to_numpy(); counts = np.bincount(y, minlength=10).astype(float)
        sampler = WeightedRandomSampler(torch.DoubleTensor(1/counts[y]), len(y), replacement=True)
        tl = DataLoader(ImageDataset(data/'train', tr, get_transform(True)), batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=pin)
        vl = DataLoader(ImageDataset(data/'train', va, get_transform()), batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=pin)
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(nn.Dropout(0.35), nn.Linear(model.classifier[1].in_features, 10))
        model = model.to(device); loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = GradScaler('cuda', enabled=pin)
        for param in model.parameters(): param.requires_grad = False
        for param in model.classifier.parameters(): param.requires_grad = True
        warm = AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(a.warmup): train_epoch(model, tl, warm, loss_fn, scaler, device)
        for param in model.parameters(): param.requires_grad = True
        head = list(model.classifier.parameters()); last = list(model.features[-2].parameters())
        used = {id(param) for param in head + last}
        other = [param for param in model.parameters() if id(param) not in used]
        opt = AdamW([{'params': other, 'lr': 2e-5}, {'params': last, 'lr': 1e-4}, {'params': head, 'lr': 4e-4}], weight_decay=1e-4)
        scheduler = CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6); best = []
        for epoch in range(1, a.epochs+1):
            tloss = train_epoch(model, tl, opt, loss_fn, scaler, device)
            vloss, prob, target = validate(model, vl, loss_fn, device)
            score = f1_score(target, prob.argmax(1), labels=np.arange(10), average='macro', zero_division=0)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best.append((vloss, state)); best.sort(key=lambda item: item[0]); best = best[:a.top_k]
            scheduler.step()
            print(f'epoch={epoch:02d} train_loss={tloss:.4f} valid_loss={vloss:.4f} valid_macro_f1={score:.4f}')
        vp = np.zeros((len(va), 10), np.float32); tp = np.zeros((len(template), 10), np.float32)
        for _, state in best:
            model.load_state_dict(state)
            _, prob, _ = validate(model, vl, loss_fn, device)
            vp += prob/len(best); tp += predict_tta(model, test_loader, device)/len(best)
        oof[vi] = vp; test += tp/a.folds
        del model
        if pin: torch.cuda.empty_cache()
    print('OOF Macro-F1:', f1_score(train['label'], oof.argmax(1), labels=np.arange(10), average='macro', zero_division=0))
    np.save(out/'oof_probabilities.npy', oof); np.save(out/'test_probabilities.npy', test)
    pred = quota_decode(test, train['label'].to_numpy()); submission = template.copy(); submission['label'] = pred
    submission.to_csv(out/'submission.csv', index=False)
    print('final class counts:', np.bincount(pred, minlength=10)); print('submit file:', out/'submission.csv')

if __name__ == '__main__': main()
