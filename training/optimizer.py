import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

def get_optimizer(
    model:torch.nn.Module,
    lr: float=1e-4,
    weight_decay:float=1e-4
)->torch.optim.Optimizer:
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[Optimizer] Adam | lr={lr} | weight_decay={weight_decay}")
    print(f"            Trainable parameters: {n_trainable:,}")

    optimizer = optim.Adam(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay,
        betas = (0.9,0.999),
        eps=1e-9
    )
    
    return optimizer

def get_scheduler(
    optimizer:torch.optim.Optimizer,
    patience : int =5,
    factor :float = 0.5,
    min_lr: float = 1e-6,
)-> ReduceLROnPlateau:
    
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=patience,
        factor=factor,
        min_lr=min_lr,
    )
    print(f"[Scheduler] ReduceLROnPlateau | patience={patience} | "
          f"factor={factor} | min_lr={min_lr}")
 
    return scheduler

def get_differential_lr_optimizer(
    model: torch.nn.Module,
    lr: float = 1e-4,
    finbert_lr: float = 1e-5,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    finbert_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'text_encoder' in name:
            finbert_params.append(param)
        else:
            other_params.append(param)

    print(f"[Optimizer] Differential Adam | main_lr={lr} | finbert_lr={finbert_lr} | "
          f"weight_decay={weight_decay}")
    print(f"            Trainable: main={sum(p.numel() for p in other_params):,}  "
          f"finbert={sum(p.numel() for p in finbert_params):,}")

    return optim.Adam(
        [
            {'params': other_params,   'lr': lr},
            {'params': finbert_params, 'lr': finbert_lr},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-9,
    )


def clip_gradients(
    model: torch.nn.Module,
    max_norm: float=1.0
)-> float:
    
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_norm
    )
    
    return grad_norm.item()