"""SMGD Configuration (Section 5.1, Appendix F)"""

import argparse


def get_parser():
    parser = argparse.ArgumentParser(description='SMGD: Structured Multi-modal Graph Disentanglement')

    # Basic settings
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)

    # Training settings
    parser.add_argument("--num_folds", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)

    # Dataset settings
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--data_path", type=str, required=True)

    # Model architecture (Table 8)
    parser.add_argument("--graph_input_dim", type=int, default=246)
    parser.add_argument("--graph_hidden_dim", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.6)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)

    # Primary loss weights (λ_M, λ_D in Eq. 16)
    parser.add_argument("--lambda_M", type=float, default=20.0, help="Weight for L_modal")
    parser.add_argument("--lambda_D", type=float, default=100.0, help="Weight for L_diag")

    # Internal weights (ε_1, ε_2, ε_3 in Table 8)
    parser.add_argument("--eps_1", type=float, default=1e-3, help="Variance balance in L_nondeg")
    parser.add_argument("--eps_2", type=float, default=100.0, help="Independence balance in L_modal")
    parser.add_argument("--eps_3", type=float, default=1.0, help="Shortcut balance in L_diag")

    # Learning rate scheduler
    parser.add_argument("--scheduler_factor", type=float, default=0.6)
    parser.add_argument("--scheduler_patience", type=int, default=10)
    parser.add_argument("--scheduler_min_lr", type=float, default=1e-7)

    # Output settings
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--log_interval", type=int, default=10)

    return parser


def print_config(args):
    print("\n" + "=" * 60)
    print("SMGD Configuration")
    print("=" * 60)
    
    print("\n[Model]")
    print(f"  Layers: {args.num_layers}, Hidden: {args.graph_hidden_dim}, Latent: {args.latent_dim}")
    
    print("\n[Training]")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}")
    
    print("\n[Loss Weights (Eq. 16)]")
    print(f"  λ_M={args.lambda_M}, λ_D={args.lambda_D}")
    print(f"  ε_1={args.eps_1}, ε_2={args.eps_2}, ε_3={args.eps_3}")
    print("=" * 60 + "\n")
