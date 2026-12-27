"""Reconstructed from the ResNet-18 script provided in this conversation.
Uses the competition package layout; pretrained weights require internet/cache.
"""
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

N_CLASSES = 10
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class ImageDataset(Dataset):
    def __init__(self, image_dir, frame, transform, labeled=True):
        self.image_dir = Path(image_dir)
        self.ids = frame['image_id'].astype(str).tolist()
        self.transform = transform
        self.labels = frame['label'].astype(int).to_numpy() if labeled else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.image_dir / f'{self.ids[index]}.png') as image:
            image = image.convert('RGB')
        image = self.transform(image)
        return image, 0 if self.labels is None else int(self.labels[index])

def get_transform(train=False):
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])

def build_model(pretrained):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(model.fc.in_features, N_CLASSES))
    return model

def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, total_num = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == 'cuda'):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        total_num += len(labels)
    return total_loss / total_num

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_num, all_prob, all_label = 0.0, 0, [], []
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * len(labels)
        total_num += len(labels)
        all_prob.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_label.append(labels.cpu().numpy())
    return total_loss / total_num, np.concatenate(all_prob), np.concatenate(all_label)

@torch.no_grad()
def predict_tta(model, loader, device):
    model.eval()
    result = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        a = model(images)
        b = model(torch.flip(images, dims=[3]))
        result.append(((torch.softmax(a, dim=1) + torch.softmax(b, dim=1)) / 2).cpu().numpy())
    return np.concatenate(result)

def quota_decode(probabilities, train_labels):
    desired = np.bincount(train_labels, minlength=N_CLASSES) / len(train_labels) * len(probabilities)
    quotas = np.floor(desired).astype(int)
    remain = len(probabilities) - quotas.sum()
    for idx in np.argsort(-(desired - quotas))[:remain]:
        quotas[idx] += 1
    slots = np.repeat(np.arange(N_CLASSES), quotas)
    rows, columns = linear_sum_assignment(-np.log(np.clip(probabilities[:, slots], 1e-12, 1.0)))
    prediction = np.empty(len(probabilities), dtype=np.int64)
    prediction[rows] = slots[columns]
    return prediction

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='run1')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--pretrained', action='store_true')
    args = parser.parse_args()
    seed_everything(args.seed)
    data_dir, output_dir = Path(args.data), Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(data_dir / 'train.csv')
    template = pd.read_csv(data_dir / 'sample_submission.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pin = device.type == 'cuda'
    print('device:', device)
    print('class counts:', np.bincount(train_df['label'], minlength=N_CLASSES))
    test_loader = DataLoader(ImageDataset(data_dir / 'test', template, get_transform(), False), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    oof_prob = np.zeros((len(train_df), N_CLASSES), dtype=np.float32)
    test_prob = np.zeros((len(template), N_CLASSES), dtype=np.float32)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (tr_idx, va_idx) in enumerate(splitter.split(train_df, train_df['label']), 1):
        print(f'\n========== Fold {fold}/{args.folds} ==========')
        seed_everything(args.seed + fold)
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        labels = tr_df['label'].to_numpy()
        counts = np.bincount(labels, minlength=N_CLASSES).astype(float)
        sampler = WeightedRandomSampler(torch.DoubleTensor(1.0 / counts[labels]), len(labels), replacement=True)
        tr_loader = DataLoader(ImageDataset(data_dir / 'train', tr_df, get_transform(True)), batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=pin)
        va_loader = DataLoader(ImageDataset(data_dir / 'train', va_df, get_transform()), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
        model = build_model(args.pretrained).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = GradScaler(enabled=device.type == 'cuda')
        best_f1, best_state = -1.0, None
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, tr_loader, optimizer, criterion, scaler, device)
            valid_loss, valid_prob, valid_label = validate(model, va_loader, criterion, device)
            valid_f1 = f1_score(valid_label, valid_prob.argmax(axis=1), labels=np.arange(N_CLASSES), average='macro', zero_division=0)
            if valid_f1 > best_f1:
                best_f1 = valid_f1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            scheduler.step()
            print(f'epoch={epoch:02d} train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} valid_macro_f1={valid_f1:.4f}')
        model.load_state_dict(best_state)
        _, valid_prob, _ = validate(model, va_loader, criterion, device)
        oof_prob[va_idx] = valid_prob
        test_prob += predict_tta(model, test_loader, device) / args.folds
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    score = f1_score(train_df['label'], oof_prob.argmax(axis=1), labels=np.arange(N_CLASSES), average='macro', zero_division=0)
    print(f'\nOOF Macro-F1: {score:.5f}')
    raw = template.copy()
    raw['label'] = test_prob.argmax(axis=1)
    raw.to_csv(output_dir / 'submission_raw.csv', index=False)
    prediction = quota_decode(test_prob, train_df['label'].to_numpy())
    submission = template.copy()
    submission['label'] = prediction
    submission.to_csv(output_dir / 'submission.csv', index=False)
    print('final class counts:', np.bincount(prediction, minlength=N_CLASSES))
    print('提交文件:', output_dir / 'submission.csv')

if __name__ == '__main__':
    main()
