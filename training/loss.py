import torch 
import torch.nn as nn

class MSELoss(nn.Module):
    
    def __init__(self, reduction:str='mean'):
        super(MSELoss,self).__init__()
        
        self.loss_fn = nn.MSELoss(reduction=reduction)
        
    def forward(self,pred:torch.Tensor, true: torch.Tensor)->torch.Tensor:
            return self.loss_fn(pred,true)
        
    
class MAELoss(nn.Module):
    
    def __init__(self,reduction:str='mean'):
        super(MAELoss,self).__init__()
        self.loss_fn = nn.L1Loss(reduction=reduction)
        
    def forward(self,pred:torch.Tensor,true: torch.Tensor)->torch.Tensor:
        return self.loss_fn(pred,true)
    
class RMSELoss(nn.Module):
    
    def __init__(self):
        super(RMSELoss,self).__init__()
        self.mse = nn.MSELoss(reduction='mean')
        
    def forward(self, pred: torch.Tensor,true: torch.Tensor)->torch.Tensor:
        return torch.sqrt(self.mse(pred,true))
    

class MAPELoss(nn.Module):
    def __init__(self,eps: float=1e-8):
        super(MAPELoss,self).__init__()
        self.eps = eps
        
    def forward(self,pred: torch.Tensor,true: torch.Tensor)->torch.Tensor:
        denominator = torch.clamp(torch.abs(true),min=self.eps)
        return torch.mean(torch.abs(pred-true)/denominator)*100.0
    
    
def get_loss(loss_name:str)->nn.Module:
    
    loss_map ={
        'mse':MSELoss,
        'mae':MAELoss,
        'rmse':RMSELoss,
        'mape':MAPELoss
    }
    
    name = loss_name.lower().strip()
    
    if name not in loss_map:
        raise ValueError(
            f"Unknown loss '{loss_name}'. "
            f"Choose from: {list(loss_map.keys())}"
        )

    return loss_map[name]()