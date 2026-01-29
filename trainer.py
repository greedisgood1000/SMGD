"""SMGD Trainer Module"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import json
import os

from utils import compute_metrics, check_nan_inf, AverageMeter
from losses import create_loss


class ShortcutClassifier(nn.Module):
    """Auxiliary classifier for evaluating shortcut neutrality (Definition 3.2)."""
    
    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        return self.fc(x)


class TrainingHistory:
    def __init__(self):
        self.history = {'total': [], 'L_nondeg': [], 'L_modal': [], 'L_diag': [], 
                       'train_acc': [], 'val_acc': []}
    
    def update(self, losses, train_acc, val_acc):
        for key in self.history:
            if key in losses:
                self.history[key].append(losses[key])
        self.history['train_acc'].append(train_acc)
        self.history['val_acc'].append(val_acc)
    
    def save(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)


class Trainer:
    def __init__(self, model, args, device):
        self.model = model
        self.args = args
        self.device = device
        
        self.config, self.loss_fn = create_loss(args)
        self.loss_fn = self.loss_fn.to(device)
        
        self.short_classifier = ShortcutClassifier(
            args.latent_dim * 4, args.graph_hidden_dim, args.num_classes, args.dropout
        ).to(device)
        self.short_optimizer = torch.optim.AdamW(
            self.short_classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        self.history = TrainingHistory()

    def train_epoch(self, train_loader, optimizer):
        self.model.train()
        self.short_classifier.train()
        loss_meter, acc_meter = AverageMeter(), AverageMeter()
        all_losses = {}

        for batch in tqdm(train_loader, desc='Training', leave=False):
            graph_v1 = batch['graph_v1'].to(self.device)
            graph_v2 = batch['graph_v2'].to(self.device)
            labels = batch['labels'].to(self.device)

            optimizer.zero_grad()
            output = self.model(graph_v1, graph_v2)
            loss, loss_dict = self.loss_fn(output, labels)

            if check_nan_inf(loss, "total_loss"):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            # Train shortcut classifier
            with torch.no_grad():
                z_short = output['z_short'].detach()
            self.short_optimizer.zero_grad()
            F.cross_entropy(self.short_classifier(z_short), labels).backward()
            self.short_optimizer.step()

            with torch.no_grad():
                acc = (torch.argmax(output['logits'], dim=1) == labels).float().mean()

            bs = labels.size(0)
            loss_meter.update(loss.item(), bs)
            acc_meter.update(acc.item(), bs)

            for k, v in loss_dict.items():
                if k not in all_losses:
                    all_losses[k] = AverageMeter()
                all_losses[k].update(v, bs)

        return loss_meter.avg, acc_meter.avg, {k: v.avg for k, v in all_losses.items()}

    @torch.no_grad()
    def validate(self, val_loader):
        self.model.eval()
        loss_meter = AverageMeter()
        all_preds, all_labels = [], []

        for batch in tqdm(val_loader, desc='Validation', leave=False):
            graph_v1 = batch['graph_v1'].to(self.device)
            graph_v2 = batch['graph_v2'].to(self.device)
            labels = batch['labels'].to(self.device)

            output = self.model(graph_v1, graph_v2)
            loss, _ = self.loss_fn(output, labels)

            loss_meter.update(loss.item(), labels.size(0))
            all_preds.append(torch.argmax(output['logits'], dim=1).cpu())
            all_labels.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        metrics = compute_metrics(all_labels, all_preds)
        return loss_meter.avg, metrics['accuracy'], metrics

    @torch.no_grad()
    def evaluate(self, test_loader):
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []

        for batch in tqdm(test_loader, desc='Evaluation', leave=False):
            graph_v1 = batch['graph_v1'].to(self.device)
            graph_v2 = batch['graph_v2'].to(self.device)
            labels = batch['labels'].to(self.device)

            output = self.model(graph_v1, graph_v2)
            logits = output['logits']

            all_preds.append(torch.argmax(logits, dim=1).cpu())
            all_labels.append(labels.cpu())
            all_probs.append(F.softmax(logits, dim=1).cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        metrics = compute_metrics(all_labels, all_preds, torch.cat(all_probs))
        return metrics['accuracy'], metrics

    def update_history(self, train_losses, train_acc, val_acc):
        self.history.update(train_losses, train_acc, val_acc)
    
    def save_history(self, save_dir, fold=None):
        os.makedirs(save_dir, exist_ok=True)
        filename = f'history_fold{fold}.json' if fold is not None else 'history.json'
        self.history.save(os.path.join(save_dir, filename))
