import torch
import torch.nn as nn 
from transformers import BertTokenizer, BertModel

class FinBERTEncoder(nn.Module):

    FINBERT_DIM = 768

    def __init__(
        self,
        model_name: str = 'ProsusAI/finbert',
        device: str = 'cpu',
        freeze: bool = True,
        unfreeze_last_n_layers: int = 0,
    ):
        super(FinBERTEncoder, self).__init__()

        self.device = device
        self.model_name = model_name

        print(f"[FinBERT] Loading tokenizer : {model_name}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)

        print(f"[FinBERT] Loading model: {model_name}")
        self.model = BertModel.from_pretrained(model_name).to(device)

        # Freeze all parameters first
        for param in self.model.parameters():
            param.requires_grad = False

        # Selectively unfreeze the last N encoder layers
        if unfreeze_last_n_layers > 0:
            n_layers = len(self.model.encoder.layer)
            for layer_idx in range(n_layers - unfreeze_last_n_layers, n_layers):
                for param in self.model.encoder.layer[layer_idx].parameters():
                    param.requires_grad = True
            self.is_fully_frozen = False
            n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"[FinBERT] Partial fine-tune: last {unfreeze_last_n_layers} of {n_layers} "
                  f"encoder layers unfrozen ({n_trainable:,} params).")
        else:
            self.is_fully_frozen = True
            print("[FinBERT] Weights frozen — used as fixed extractor.")

        print(f"[FinBERT] Ready on device: {device}")

    def forward(self, texts: list) -> torch.Tensor:

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
        )

        input_ids      = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        if self.is_fully_frozen:
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

        return outputs.last_hidden_state[:, 0, :]
    
        
        