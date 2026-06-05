import torch
import torch.nn as nn 
from transformers import BertTokenizer, BertModel

class FinBERTEncoder(nn.Module):
    
    FINBERT_DIM = 768
    
    def __init__(
        self,
        model_name:str='ProsusAI/finbert',
        device:str='cpu',
        freeze:bool=True
    ):
        super(FinBERTEncoder,self).__init__()
        
        self.device = device
        self.model_name = model_name
        
        print(f"[FinBERT] Loading tokenizer : {model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        print(f"[FinBERT] Loading tokenizer: {model_name}")
        self.model = BertModel.from_pretrained(model_name)
        self.model = self.model.to(device)
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad=False
            print("[FinBERT] Weights frozen - used as fixed extractor.")
            
        else :
                        print("[FinBERT] Weights unfrozen — will be fine-tuned (high memory cost).")
 
        print(f"[FinBERT] Ready on device: {device}")

    def forward(self, texts:list)->torch.Tensor:
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation = True,
            max_length = 512,
            return_tensors = 'pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids = input_ids,
                attention_mask =  attention_mask
            )
            
        cls_embedding = outputs.last_hidden_state[:,0,:]
        
        return cls_embedding
    
        
        