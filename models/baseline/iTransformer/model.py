import torch
import torch.nn as nn 
import torch.nn.functional as F 
from models.baseline.iTransformer.embedding import DataEmbedding_inverted
from models.baseline.iTransformer.encoder import Encoder, EncoderLayer
from models.baseline.iTransformer.attention import FullAttention,AttentionLayer
import numpy as np 


class Model(nn.Module):
    
    def __init__(self, configs):
        super(Model,self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len,configs.d_model,configs.embed, configs.freq,configs.dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False,configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),configs.d_model,configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(configs.d_model, configs.pred_len,bias = True)
        if self.task_name == "imputation":
            self.projection = nn.Linear(configs.d_model,configs.seq_len,bias=True)
        if self.task_name == "anomaly_detection":
            self.projection =nn.Linear(configs.d_model,configs.seq_len,bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model*configs.enc_in, configs.num_class)
    
    
    def forecast(self,x_enc,x_mark_enc,x_dec,x_mark_dec):
        
        means = x_enc.mean(1,keepdim=True).detach()
        x_enc = x_enc-means
        stdev = torch.sqrt(torch.var(x_enc,dim=1,keepdim=True,unbiased=False)+1e-5)
        x_enc/=stdev
        
        _,_,N = x_enc.shape
        
        enc_out = self.enc_embedding(x_enc,x_mark_enc)
        enc_out,attns = self.encoder(enc_out,attn_mask = None)
        
        dec_out = self.projection(enc_out).permute(0,2,1)[:,:,:N] 
        
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out     
            
    def forward(self,x_enc,x_mark_enc,x_dec,x_mark_dec,mask=None):
        if self.task_name=='long_term_forecast' or self.task_name=='short_term_forecast':
            dec_out = self.forecast(x_enc,x_mark_enc,x_dec,x_mark_dec)
            return dec_out[:,-self.pred_len:,:]
        
        return None
