import torch
import torch.nn as nn

class TextTimeSeriesFusion(nn.Module):
    
    def __init__(
        self,
        text_embed_dim:int=768,
        d_model:int=512,
        dropout:float=0.1
    ):
        super(TextTimeSeriesFusion,self).__init__()
        
        self.text_projection = nn.Linear(text_embed_dim,d_model,bias=True)
        
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(
        self,
        ts_tokens:torch.Tensor,
        text_emb: torch.Tensor
    )->torch.Tensor:
        
        text_proj = self.text_projection(text_emb)
        text_proj = self.dropout(text_proj)
        
        text_token = text_proj.unsqueeze(1)
        
        combined = torch.cat([ts_tokens,text_token],dim = 1)
        
        return combined