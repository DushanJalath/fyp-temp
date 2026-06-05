import torch
import torch.nn as nn
from math import sqrt

class CrossModalAttention(nn.Module):
    
    def __init__(
        self,
        d_model:int=512,
        n_heads:int =8,
        dropout :float = 0.1
    ):
        super(CrossModalAttention,self).__init__()
        
        assert d_model%n_heads==0,\
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model//n_heads
        
        self.query_proj = nn.Linear(d_model,d_model,bias=False)
        self.key_proj = nn.Linear(d_model,d_model,bias=False)
        self.value_proj = nn.Linear(d_model,d_model,bias=False)
        
        self.out_proj = nn.Linear(d_model,d_model,bias=False)
        
        self.dropout = nn.Dropout(p=dropout)
        self.scale = 1.0/sqrt(self.d_k)
        
        def forward(
            self,
            query: torch.Tensor,
            context:torch.Tensor,
            return_attention:bool=False
        ):
            B, Lq= query.shape
            _,Lc = context.shape
            H = self.n_heads
            dk=self.d_k
            
            Q = self.query_proj(query).view(B,Lq,H,dk).transpose(1,2)
            K = self.key_proj(context).view(B,Lc,H,dk).transpose(1,2)
            V = self.value_proj(context).view(B,Lc,H,dk).transpose(1,2)
            
            scores = torch.matmul(Q,K.transpose(-2,-1))*self.scale
            
            weights = self.dropout(torch.softmax(scores,dim=-1))
            
            attended = torch.matmul(weights,V)
            
            attended = attended.transpose(1,2).contiguous().view(B,Lq,-1)
            output = self.out_proj(attended)
            
            if return_attention:
                return output,weights
            return output,None