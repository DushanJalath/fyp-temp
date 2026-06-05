import torch
import torch.nn as nn 
import torch.nn.functional as F 

class TemporalDecayLearner(nn.Module):
    """
    Learns a smooth temporal influence profile using only 3 parameters:
    - onset   : when does the event start affecting the forecast
    - peak    : which step has maximum influence
    - decay   : how fast the influence diminishes

    This is better than learning 12 independent weights on small datasets
    because it enforces physically meaningful temporal structure.
    """
    def __init__(self, text_dim=768, hidden_dim=128, pred_len=12):
        super().__init__()
        self.pred_len = pred_len

        self.encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)   # output: [onset, peak, decay]
        )

    def forward(self, text_emb):
        # text_emb: [B, 768]
        params = torch.sigmoid(self.encoder(text_emb))  # [B, 3] all in (0,1)

        onset = params[:, 0]   # [B] — when influence starts (0=immediately)
        peak  = params[:, 1]   # [B] — where influence peaks (0=t+1, 1=t+12)
        decay = params[:, 2]   # [B] — how fast it decays (0=slow, 1=fast)

        # Generate smooth Gaussian-shaped influence profile
        steps = torch.linspace(0, 1, self.pred_len).to(text_emb.device)  # [12]
        steps = steps.unsqueeze(0).expand(text_emb.shape[0], -1)         # [B, 12]

        peak_pos = peak.unsqueeze(1)    # [B, 1]
        decay_s  = (decay * 2 + 0.5).unsqueeze(1)  # [B, 1] controls width

        # Gaussian profile centred at peak_pos
        weights = torch.exp(-decay_s * (steps - peak_pos) ** 2)          # [B, 12]
        weights = weights * (1 - onset.unsqueeze(1))                      # suppress onset
        weights = torch.sigmoid(weights)                                   # (0, 1)

        return weights

class TemporalInfluenceLearner(nn.Module):
    
    def __init__(
        self,
        text_dim: int = 768,
        hidden_dim: int = 256,
        pred_len: int = 12,
        dropout: float = 0.1
    ):
        super(TemporalInfluenceLearner,self).__init__()
        
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.pred_len = pred_len
        
        
        self.fc1= nn.Linear(text_dim,hidden_dim,bias = True)
        
        self.relu = nn.ReLU()
        
        self.dropout = nn.Dropout(p=dropout)
        
        self.fc2 = nn.Linear(hidden_dim,pred_len, bias=True)
        
        # nn.init.zeros_(self.fc2.weight)
        # nn.init.zeros_(self.fc2.bias)
        
        n_params = sum(p.numel() for p in self.parameters())
        
        
    def forward(self, text_emb:torch.Tensor)->torch.Tensor:
        
        x = self.fc1(text_emb)
        
        x = self.relu(x)
        
        x = self.dropout(x)
        
        logits = self.fc2(x)
        
        # influence_weights = F.softmax(logits, dim=1)
        
        influence_weights = torch.sigmoid(logits)
        
        return influence_weights
    
    
def compute_smoothness_loss(influence_weights : torch.Tensor)->torch.Tensor:
    
    diffs = influence_weights[:,1:]-influence_weights[:,:-1]
    
    smoothness_loss = torch.mean(diffs**2)
    
    return smoothness_loss

# FIXED:
def apply_influence_weights(dec_out, influence_weights):
    H = influence_weights.shape[1]   # pred_len = 12


    scaled_weights = influence_weights * H       

    weights_expanded = scaled_weights.unsqueeze(-1)  
    return dec_out * weights_expanded                