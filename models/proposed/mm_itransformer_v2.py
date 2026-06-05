import torch
import torch.nn as nn 

from models.baseline.iTransformer.embedding import DataEmbedding_inverted
from models.baseline.iTransformer.encoder import Encoder,EncoderLayer
from models.baseline.iTransformer.attention import FullAttention, AttentionLayer

from models.baseline.mm_itransformer.text_encoder import FinBERTEncoder
from models.baseline.mm_itransformer.fusion import TextTimeSeriesFusion

from models.proposed.influence_module import (
    TemporalInfluenceLearner,
    apply_influence_weights
)

class MMiTransformerV2(nn.Module):
    
    def __init__(self, configs):
        super(MMiTransformerV2,self).__init__()
        
        self.seq_len = configs.seq_len
        self.pred_len  = configs.pred_len
        
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout
        )
        
        self.text_encoder = FinBERTEncoder(
            model_name=getattr(configs, 'finbert_model','ProsusAI/finbert'),
            device = getattr(configs,'device','cpu'),
            freeze=True
        )

        til_hidden = getattr(configs,'til_hidden_dim',256)
        self.til = TemporalInfluenceLearner(
            text_dim   = getattr(configs, 'text_embed_dim', 768) + configs.d_model,  # 768 + 512
            hidden_dim = getattr(configs, 'til_hidden_dim', 256),
            pred_len   = configs.pred_len,
            dropout    = configs.dropout,
        )
                
        self.fusion = TextTimeSeriesFusion(
            text_embed_dim=getattr(configs,'text_embed_dim',768),
            d_model = configs.d_model,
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
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation = configs.activation
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )
        
        
        self.projection = nn.Linear(configs.d_model,configs.pred_len,bias = True)
        
        self.text_forecast = nn.Sequential(
            nn.Linear(getattr(configs, 'text_embed_dim', 768), 256),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(256, configs.pred_len)
        )
        
        self.text_gate = nn.Sequential(
            nn.Linear(getattr(configs, 'text_embed_dim', 768), 1),
            nn.Sigmoid()
        )
        
        # Zero-init text_forecast so initial correction = 0
        # Model starts IDENTICAL to MM-iTransformer at epoch 0
        # Gradually learns useful text corrections as training proceeds
        nn.init.zeros_(self.text_forecast[-1].weight)
        nn.init.zeros_(self.text_forecast[-1].bias)

        # Gate starts nearly CLOSED — text barely used initially
        # sigmoid(-4) ≈ 0.018  →  gate opens gradually as text proves useful
        nn.init.constant_(self.text_gate[0].bias, -4.0)
                
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"[MMiTransformerV2] Initialised.")
        print(f"  seq_len={configs.seq_len} | pred_len={configs.pred_len}")
        print(f"  d_model={configs.d_model} | n_heads={configs.n_heads} | e_layers={configs.e_layers}")
        print(f"  TIL hidden_dim={til_hidden}")
        print(f"  Total params     : {total:,}")
        print(f"  Trainable params : {trainable:,}  (FinBERT frozen)")


    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec: torch.Tensor,
        x_mark_dec : torch.Tensor,
        texts : list   
    ):
        means = x_enc.mean(1,keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc,dim=1,keepdim=True,unbiased=False)+1e-5
        )
        x_enc = x_enc/stdev
        
        _,_,N = x_enc.shape
        
        text_emb = self.text_encoder(texts)
        
        ts_tokens = self.enc_embedding(x_enc,x_mark_enc)
        
        ts_summary = ts_tokens.mean(dim=1)
        
        til_input = torch.cat([text_emb,ts_summary],dim=-1)
        
        
        influence_weights = self.til(til_input)
        
        
        combined = self.fusion(ts_tokens,text_emb)
        
        enc_out, _ = self.encoder(combined, attn_mask = None)
        
        # dec_out = self.projection(enc_out[:,:N,:]).permute(0,2,1)
        dec_out_base = self.projection(enc_out[:, :N, :]).permute(0, 2, 1)
        
        # dec_out = apply_influence_weights(dec_out,influence_weights)
        # REPLACE WITH:
        text_correction = self.text_forecast(text_emb)                          # [B, pred_len]
        text_correction = text_correction.unsqueeze(-1).expand(-1, -1, N)       # [B, pred_len, N]
        gate            = self.text_gate(text_emb)                              # [B, 1]
        # modulated_text  = text_correction * influence_weights.unsqueeze(-1) * gate.unsqueeze(-1)
        modulated_text = text_correction * influence_weights.unsqueeze(-1) * gate.unsqueeze(-1)
                
        dec_out = dec_out_base + modulated_text 
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        
        return dec_out, influence_weights
    
    def get_influence_weights(
        self,
        x_enc:torch.Tensor,
        texts : list,
    )->torch.Tensor:
       
        with torch.no_grad():
            _,influence_weights =self.forward(
                x_enc,None,None,None,texts
            ) 
            
            return influence_weights
        