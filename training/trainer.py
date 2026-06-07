import os
import time
import math
import mlflow
import torch
import torch.nn as nn 
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from training.loss import get_loss
from training.optimizer import get_optimizer, get_differential_lr_optimizer, get_scheduler, clip_gradients
from utils.logger import get_logger

logger = get_logger("trainer",log_dir = "experiments/logs")

class EarlyStopping:
    
    def __init__(
        self,
        patience:int=10,
        min_delta:float=1e-6,
        checkpoint_path:str="experiments/checkpoints/best_model.pt",
        verbose:bool=True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.verbose = verbose
        
        self.best_loss = math.inf
        self.counter = 0
        self.best_epoch = 0
        self.should_stop = False
        
        os.makedirs(os.path.dirname(checkpoint_path),exist_ok=True)
        
        
    def step (self, val_loss:float, model:nn.Module,epoch:int)->bool:
        
        improved = val_loss<(self.best_loss-self.min_delta)
        
        if improved :
            self.best_loss=val_loss
            self.best_epoch=epoch
            self.counter=0
            
            torch.save(model.state_dict(),self.checkpoint_path)
            
            if self.verbose:
                logger.info(
                    f"[EarlyStopping] val_loss improved to {val_loss:.6f} "
                    f"→ checkpoint saved at epoch {epoch}"
                )
        
        else:
            self.counter +=1
            if self.verbose:
                logger.info(
                    f"[EarlyStopping] No improvement for {self.counter}/{self.patience} epochs "
                    f"(best={self.best_loss:.6f} at epoch {self.best_epoch})"
                )
            
            if self.counter>=self.patience:
                self.should_stop=True 
                logger.info(
                    f"[EarlyStopping] Stopping early at epoch {epoch}. "
                    f"Best val_loss={self.best_loss:.6f} at epoch {self.best_epoch}"
                )
 
        return self.should_stop
    
    def load_best(self,model:nn.Module)->None:
        
        if os.path.exists(self.checkpoint_path):
            model.load_state_dict(torch.load(self.checkpoint_path))
            logger.info(
                f"[EarlyStopping] Best weights restored from: {self.checkpoint_path}"
            )
        else:
            logger.warning(
                f"[EarlyStopping] Checkpoint not found at: {self.checkpoint_path}"
            )

class Trainer:
    
    def __init__(
        self,
        model: nn.Module,
        train_loader:DataLoader,
        val_loader:DataLoader,
        cfg: DictConfig,
        use_text : bool = True,
        device : str = None
    ):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model = model.to(device)
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg= cfg
        self.use_text = use_text
        
        loss_name = getattr(cfg.training, 'loss', 'mse')
        self.criterion = get_loss(loss_name).to(device)

        # Differential LR when FinBERT layers are partially unfrozen
        finbert_lr = getattr(cfg.training, 'finbert_lr', 0.0)
        if finbert_lr > 0:
            self.optimizer = get_differential_lr_optimizer(
                model,
                lr=cfg.training.lr,
                finbert_lr=finbert_lr,
                weight_decay=cfg.training.weight_decay,
            )
        else:
            self.optimizer = get_optimizer(
                model,
                lr=cfg.training.lr,
                weight_decay=cfg.training.weight_decay,
            )
        
        self.scheduler = get_scheduler(
            self.optimizer,
            patience=max(3, cfg.training.patience // 3),
            factor = 0.5
        )
        
        checkpoint_dir = getattr(cfg.checkpoints,'save_dir','experiments/checkpoints')
        experiment_name = getattr(cfg.experiment,'name','experiment')
        checkpoint_path = os.path.join(checkpoint_dir,f"{experiment_name}_best.pt")
        
        self.early_stopping= EarlyStopping(
            patience=cfg.training.patience,
            checkpoint_path=checkpoint_path,
            verbose = True
        )
        
        self.grad_clip          = getattr(cfg.training, 'grad_clip', 1.0)
        self.lambda_smooth      = getattr(cfg.training, 'lambda_smooth', 0.0)
        self.lambda_contrastive = getattr(cfg.training, 'lambda_contrastive', 0.0)
        self.contrastive_margin = getattr(cfg.training, 'contrastive_margin', 0.5)
        self.noise_sigma        = getattr(cfg.training, 'noise_sigma', 0.0)
        logger.info(f"  lambda_smooth      : {self.lambda_smooth}")
        logger.info(f"  lambda_contrastive : {self.lambda_contrastive}")
        logger.info(f"  noise_sigma        : {self.noise_sigma}")

        logger.info(f"[Trainer] Initialised")
        logger.info(f"  Device    : {device}")
        logger.info(f"  use_text  : {use_text}")
        logger.info(f"  Loss      : {loss_name}")
        logger.info(f"  Epochs    : {cfg.training.epochs}")
        logger.info(f"  Patience  : {cfg.training.patience}")

    # def _forward_pass(self, batch:dict)->torch.Tensor:
        
    #     x = batch['x'].to(self.device)
        
    #     if self.use_text:
    #         texts = batch['text']
    #         pred = self.model(x,None,None,None,texts)
            
    #     else:
    #         pred = self.model (x,None,None,None)
    #     return pred
    
    def _forward_pass(self, batch: dict):
    
        x = batch['x'].to(self.device)

        if self.use_text:
            texts = batch['text']
            output = self.model(x, None, None, None, texts)

            # V2 returns a tuple; V1 returns a tensor
            if isinstance(output, tuple):
                pred, influence_weights = output
            else:
                pred             = output
                influence_weights = None
        else:
            pred              = self.model(x, None, None, None)
            influence_weights = None

        return pred, influence_weights

    
    # def _train_epoch(self)-> tuple:
    #     self.model.train()
        
    #     total_loss = 0.0
    #     total_gnorm = 0.0
    #     n_batches = len(self.train_loader)
        
    #     for batch_idx,batch in enumerate(self.train_loader):
            
    #         self.optimizer.zero_grad(set_to_none=True)
            
    #         pred = self._forward_pass(batch)
    #         true = batch['y'].to(self.device)
            
            
    #         loss = self.criterion(pred,true)
            
    #         loss.backward()
            
    #         grad_norm = clip_gradients(self.model,max_norm=self.grad_clip)
            
    #         self.optimizer.step()
            
    #         total_loss+=loss.item()
            
    #         total_gnorm+=grad_norm
            
    #     return total_loss/n_batches, total_gnorm/n_batches
    
       # REPLACE WITH THIS (renamed + smoothness loss added):
    def _train_epoch(self) -> tuple:
        from models.proposed.influence_module import compute_smoothness_loss

        self.model.train()
        total_loss        = 0.0
        total_gnorm       = 0.0
        total_smooth      = 0.0
        total_contrastive = 0.0
        n_batches         = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad(set_to_none=True)

            # Gaussian noise augmentation (training only, noise_sigma=0 disables it)
            if self.noise_sigma > 0:
                noisy_batch = dict(batch)
                noisy_batch['x'] = batch['x'] + torch.randn_like(batch['x']) * self.noise_sigma
                pred, influence_weights = self._forward_pass(noisy_batch)
            else:
                pred, influence_weights = self._forward_pass(batch)
            true = batch['y'].to(self.device)

            mse_loss = self.criterion(pred, true)
            loss     = mse_loss

            # Smoothness regularisation (B1/V2/V3)
            if influence_weights is not None and self.lambda_smooth > 0:
                smooth_loss   = compute_smoothness_loss(influence_weights)
                loss          = loss + self.lambda_smooth * smooth_loss
                total_smooth += smooth_loss.item()

            # E1: Contrastive TIL loss — push news vs no-news profiles apart
            if influence_weights is not None and self.lambda_contrastive > 0:
                texts        = batch['text']
                news_mask    = torch.tensor(
                    [t.strip().lower() != 'no news' for t in texts],
                    dtype=torch.bool, device=self.device
                )
                no_news_mask = ~news_mask

                if news_mask.any() and no_news_mask.any():
                    mean_news    = influence_weights[news_mask].mean(0)
                    mean_no_news = influence_weights[no_news_mask].mean(0)
                    dist         = torch.norm(mean_news - mean_no_news, p=2)
                    # Penalise only when profiles are too similar (margin hinge)
                    contrastive_loss   = torch.clamp(self.contrastive_margin - dist, min=0)
                    loss               = loss + self.lambda_contrastive * contrastive_loss
                    total_contrastive += contrastive_loss.item()

            loss.backward()
            grad_norm = clip_gradients(self.model, max_norm=self.grad_clip)
            self.optimizer.step()

            total_loss  += mse_loss.item()
            total_gnorm += grad_norm

        return (
            total_loss        / n_batches,
            total_gnorm       / n_batches,
            total_smooth      / n_batches,
            total_contrastive / n_batches,
        )

    
    def _val_epoch(self) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches  = len(self.val_loader)

        with torch.no_grad():
            for batch in self.val_loader:
                pred, _ = self._forward_pass(batch)  # unpack tuple, ignore weights
                true = batch['y'].to(self.device)
                loss = self.criterion(pred, true)
                total_loss += loss.item()

        return total_loss / n_batches

    
    def train(self)-> dict:
        logger.info("=" * 60)
        logger.info("  Training started")
        logger.info("=" * 60)
 
        history = {
            'train_loss': [],
            'val_loss':   [],
        }
 
        for epoch in range(1, self.cfg.training.epochs + 1):
 
            epoch_start = time.time()
 
            train_loss, grad_norm, smooth_loss, contrastive_loss = self._train_epoch()
 
            val_loss = self._val_epoch()
 
            self.scheduler.step(val_loss)
 
            current_lr = self.optimizer.param_groups[0]['lr']
 
            epoch_time = time.time() - epoch_start
 
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
 
            log_every = getattr(self.cfg.logging, 'log_every_n_epochs', 1)
            if epoch % log_every == 0 or epoch == 1:
                logger.info(
                    f"Epoch [{epoch:03d}/{self.cfg.training.epochs}] | "
                    f"train_loss={train_loss:.6f} | "
                    f"val_loss={val_loss:.6f} | "
                    f"lr={current_lr:.2e} | "
                    f"grad_norm={grad_norm:.4f} | "
                    f"time={epoch_time:.1f}s"
                )
 
            mlflow.log_metrics(
                {
                    'train_loss':         train_loss,
                    'val_loss':           val_loss,
                    'learning_rate':      current_lr,
                    'grad_norm':          grad_norm,
                    'smoothness_loss':    smooth_loss,
                    'contrastive_loss':   contrastive_loss,
                    'epoch_time_seconds': epoch_time,
                },
                step=epoch,
            )

 
            stop = self.early_stopping.step(val_loss, self.model, epoch)
 
            if stop:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break
 
        logger.info("Restoring best model weights from checkpoint...")
        self.early_stopping.load_best(self.model)
 
        checkpoint_path = self.early_stopping.checkpoint_path
        if os.path.exists(checkpoint_path):
            mlflow.log_artifact(checkpoint_path)
            logger.info(f"Best checkpoint logged to MLflow: {checkpoint_path}")
 
        best_epoch    = self.early_stopping.best_epoch
        best_val_loss = self.early_stopping.best_loss
 
        history['best_epoch']    = best_epoch
        history['best_val_loss'] = best_val_loss
 
        mlflow.log_metrics({
            'best_val_loss': best_val_loss,
            'best_epoch':    float(best_epoch),
        })
 
        logger.info("=" * 60)
        logger.info(f"  Training complete.")
        logger.info(f"  Best val_loss : {best_val_loss:.6f} at epoch {best_epoch}")
        logger.info("=" * 60)
 
        return history
