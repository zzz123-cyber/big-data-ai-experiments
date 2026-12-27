"""WideResNet-28-2 from-scratch experiment, reconstructed from chat."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from train_resnet18 import ImageDataset, seed_everything, quota_decode, predict_tta, validate, N_CLASSES

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.12, 0.12, 0.10, 0.03),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.3, 3.3), value='random'),
    ])

def valid_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class WideBasicBlock(nn.Module):
    def __init__(self, inc, outc, stride, dropout):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inc)
        self.conv1 = nn.Conv2d(inc, outc, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outc)
        self.conv2 = nn.Conv2d(outc, outc, 3, 1, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout)
        self.shortcut = nn.Identity() if stride == 1 and inc == outc else nn.Conv2d(inc, outc, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x), inplace=True)
        shortcut = x if isinstance(self.shortcut, nn.Identity) else self.shortcut(out)
        out = self.conv1(out)
        out = self.dropout(F.relu(self.bn2(out), inplace=True))
        return self.conv2(out) + shortcut

class WideResNet(nn.Module):
    def __init__(self, depth=28, widen_factor=2, dropout=0.30):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        widths = [16, 16*widen_factor, 32*widen_factor, 64*widen_factor]
        self.inc = widths[0]
        self.conv1 = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        self.layer1 = self._layer(widths[1], n, 1, dropout)
        self.layer2 = self._layer(widths[2], n, 2, dropout)
        self.layer3 = self._layer(widths[3], n, 2, dropout)
        self.bn = nn.BatchNorm2d(widths[3])
        self.fc = nn.Linear(widths[3], N_CLASSES)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear): nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)

    def _layer(self, outc, n, stride, dropout):
        blocks = []
        for s in [stride] + [1] * (n - 1):
            blocks.append(WideBasicBlock(self.inc, outc, s, dropout))
            self.inc = outc
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.conv1(x))))
        return self.fc(torch.flatten(F.avg_pool2d(F.relu(self.bn(x), inplace=True), 8), 1))

def train_epoch(model, loader, optimizer, loss_fn, scaler, device):
    model.train(); total = 0.0; n = 0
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
    p.add_argument('--data', default='data'); p.add_argument('--output', default='run_wrn28_2')
    p.add_argument('--folds', type=int, default=5); p.add_argument('--epochs', type=int, default=250)
    p.add_argument('--top-k', type=int, default=3); p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args(); seed_everything(a.seed)
    if a.top_k < 1 or a.epochs < 1: p.error('top-k and epochs must be positive')
    data, out = Path(a.data), Path(a.output); out.mkdir(parents=True, exist_ok=True)
    train, template = pd.read_csv(data/'train.csv'), pd.read_csv(data/'sample_submission.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); pin = device.type == 'cuda'
    if pin: torch.backends.cudnn.benchmark = True
    print('device:', device)
    test_loader = DataLoader(ImageDataset(data/'test', template, valid_transform(), False), batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=pin)
    oof = np.zeros((len(train), 10), np.float32); test = np.zeros((len(template), 10), np.float32)
    splitter = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    for fold, (ti, vi) in enumerate(splitter.split(train, train['label']), 1):
        print(f'\n========== Fold {fold}/{a.folds} =========='); seed_everything(a.seed + fold)
        tr, va = train.iloc[ti].reset_index(drop=True), train.iloc[vi].reset_index(drop=True)
        y = tr['label'].to_numpy(); counts = np.bincount(y, minlength=10).astype(float)
        sampler = WeightedRandomSampler(torch.DoubleTensor(1/counts[y]), len(y), replacement=True)
        tl = DataLoader(ImageDataset(data/'train', tr, train_transform()), batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=pin)
        vl = DataLoader(ImageDataset(data/'train', va, valid_transform()), batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=pin)
        model = WideResNet().to(device); loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        opt = SGD(model.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4)
        scheduler = CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)
        scaler = GradScaler('cuda', enabled=pin); best = []
        for epoch in range(1, a.epochs+1):
            tloss = train_epoch(model, tl, opt, loss_fn, scaler, device)
            vloss, prob, target = validate(model, vl, loss_fn, device)
            score = f1_score(target, prob.argmax(1), labels=np.arange(10), average='macro', zero_division=0)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best.append((vloss, state)); best.sort(key=lambda item: item[0]); best = best[:a.top_k]
            scheduler.step()
            print(f'epoch={epoch:03d} train_loss={tloss:.4f} valid_loss={vloss:.4f} valid_macro_f1={score:.4f}')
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
    raw = template.copy(); raw['label'] = test.argmax(1); raw.to_csv(out/'submission_raw.csv', index=False)
    pred = quota_decode(test, train['label'].to_numpy()); submission = template.copy(); submission['label'] = pred
    submission.to_csv(out/'submission.csv', index=False)
    print('final class counts:', np.bincount(pred, minlength=10)); print('submit file:', out/'submission.csv')

if __name__ == '__main__': main()
