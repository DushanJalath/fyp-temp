import torch
import torch.nn as nn 

from ..iTransformer.embedding import DataEmbedding_inverted
from ..iTransformer.encoder import Encoder,EncoderLayer
from ..iTransformer.attention import FullAttention, AttentionLayer

from ..mm_itransformer.text_encoder import FinBERTEncoder
from ..mm_itransformer.fusion import TextTimeSeriesFusion

class MMiTrasnformer(nn.Module):
    
    def __init__(self,configs):
        super(MMiTrasnformer,self).__init__()
        
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        
        
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout
        )
        
        self.text_encoder = FinBERTEncoder(
            model_name=getattr(configs,'finbert_model','ProsusAI/finbert'),
            device = getattr(configs,'device','cpu'),
            freeze=True
        )
        
        self.fusion = TextTimeSeriesFusion(
            text_embed_dim=getattr(configs,'text_embed_dim',768),
            d_model=configs.d_model,
            dropout=configs.dropout
        )
        
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False
                        ),
                        configs.d_model,
                        configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation = configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
 
        print(f"[MMiTransformer] Initialised.")
        print(f"  seq_len={configs.seq_len}, pred_len={configs.pred_len}")
        print(f"  d_model={configs.d_model}, n_heads={configs.n_heads}, e_layers={configs.e_layers}")
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"  Trainable params : {trainable:,}  (frozen FinBERT excluded)")
        print(f"  Total params     : {total:,}")

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec: torch.Tensor,
        texts: torch.Tensor,
        
    )->torch.Tensor:
        
        means = x_enc.mean(1,keepdim=True).detach()
        x_enc = x_enc-means
        stdev = torch.sqrt(
            torch.var(x_enc,dim=1,keepdim=True,unbiased=False)+1e-5
        )
        
        x_enc = x_enc / stdev
        
        _,_,N = x_enc.shape
        
        text_emb = self.text_encoder(texts)
        
        ts_tokens = self.enc_embedding(x_enc,x_mark_enc)
        
        combined = self.fusion(ts_tokens,text_emb)
        
        enc_out, attns = self.encoder(combined, attn_mask=None)
        
        dec_out = self.projection(enc_out[:,:N,:]).permute(0,2,1)
        
        dec_out = dec_out*(stdev[:,0,:].unsqueeze(1).repeat(1,self.pred_len,1))
        dec_out = dec_out+(means[:,0,:].unsqueeze(1).repeat(1,self.pred_len,1))
        
        return dec_out