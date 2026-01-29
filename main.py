"""
SMGD: Structured Multi-modal Graph Disentanglement for Psychiatric Diagnosis

Four disentangled subspaces (Section 3.2, Eq. 2):
    Z_S: Shared diagnostic evidence (cross-modal, diagnosis-relevant)
    Z_C: Complementary diagnostic evidence (modality-specific, diagnosis-relevant)
    Z_I: Incidental consensus (cross-modal, diagnosis-irrelevant)
    Z_N: Modality-specific nuisances (modality-specific, diagnosis-irrelevant)

Usage:
    python main.py --data_path /path/to/dataset.pth --result_dir ./results
"""

import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import torch
import warnings
from datetime import datetime
from sklearn.model_selection import StratifiedKFold

from config import get_parser, print_config
from dataset import DualGraphDataset, collate_fn
from models import SMGD
from trainer import Trainer
from utils import set_seed, print_model_summary

warnings.filterwarnings("ignore")


def create_data_loaders(train_dataset, val_dataset, test_dataset, args):
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=4, 
                         collate_fn=collate_fn, pin_memory=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def train_fold(args, train_dataset, val_dataset, test_dataset, fold_idx, device):
    print(f"\n{'=' * 60}\nFold {fold_idx + 1}/{args.num_folds}\n{'=' * 60}")

    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset, args
    )

    model = SMGD(
        input_dim=args.graph_input_dim,
        hidden_dim=args.graph_hidden_dim,
        latent_dim=args.latent_dim,
        num_classes=args.num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_heads=args.num_heads,
    ).to(device)

    if fold_idx == 0:
        print_model_summary(model, "SMGD")

    trainer = Trainer(model, args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=args.scheduler_factor,
        patience=args.scheduler_patience, min_lr=args.scheduler_min_lr
    )

    best_val_acc, best_model_state = 0.0, None
    fold_dir = os.path.join(args.result_dir, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss, train_acc, train_losses = trainer.train_epoch(train_loader, optimizer)
        val_loss, val_acc, val_metrics = trainer.validate(val_loader)
        
        scheduler.step(val_acc)
        trainer.update_history(train_losses, train_acc, val_acc)

        if epoch % args.log_interval == 0 or epoch == args.epochs - 1:
            print(f"Epoch {epoch:3d} | Loss: {train_loss:.4f} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

    model.load_state_dict(best_model_state)
    test_acc, test_metrics = trainer.evaluate(test_loader)
    
    torch.save({
        'model_state_dict': best_model_state,
        'val_acc': best_val_acc,
        'test_metrics': test_metrics,
        'args': vars(args)
    }, os.path.join(fold_dir, "best_model.pt"))

    print(f"\nFold {fold_idx + 1}: Val={best_val_acc:.4f}, Test ACC={test_metrics['accuracy']:.4f}, "
          f"F1={test_metrics['f1']:.4f}, MCC={test_metrics['mcc']:.4f}")
    
    trainer.save_history(fold_dir, fold_idx)
    return test_metrics


def main():
    parser = get_parser()
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    set_seed(args.seed)
    print_config(args)
    os.makedirs(args.result_dir, exist_ok=True)

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Dataset not found: {args.data_path}")
    
    dataset = DualGraphDataset()
    dataset.load(args.data_path)
    print(f"Dataset: {len(dataset)} samples")

    labels = dataset.labels
    if torch.is_tensor(labels):
        labels = labels.numpy()

    skf = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    all_metrics = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        train_subset = torch.utils.data.Subset(dataset, train_idx.tolist())
        test_subset = torch.utils.data.Subset(dataset, test_idx.tolist())

        train_size = int(len(train_subset) * 0.9)
        val_size = len(train_subset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_subset, [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )

        fold_metrics = train_fold(args, train_dataset, val_dataset, test_subset, fold_idx, device)
        all_metrics.append(fold_metrics)

    print("\n" + "=" * 60 + "\nCross-Validation Results\n" + "=" * 60)
    metric_names = ['accuracy', 'recall', 'specificity', 'precision', 'f1', 'mcc']
    results = {}

    for name in metric_names:
        values = [m[name] for m in all_metrics]
        mean_val = sum(values) / len(values)
        std_val = (sum((v - mean_val) ** 2 for v in values) / len(values)) ** 0.5
        results[name] = (mean_val, std_val)
        print(f"{name.upper():12s}: {mean_val:.4f} ± {std_val:.4f}")

    with open(os.path.join(args.result_dir, "results.txt"), 'w') as f:
        f.write(f"SMGD Results - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        for name in metric_names:
            mean_val, std_val = results[name]
            f.write(f"{name}: {mean_val:.4f} ± {std_val:.4f}\n")

    print(f"\nResults saved to {args.result_dir}")


if __name__ == "__main__":
    main()
