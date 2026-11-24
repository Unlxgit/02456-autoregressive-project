from torch import nn, cat, full, int32, arange, tensor, log_softmax
from ..utils.utils import windowed_batch, load_frozen_model
import numpy as np


class ClassifierFreeGuided(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, layers, families):
        super().__init__()

        #Embedding of tokens
        self.padding_value = 0
        self.vocab_size = len(vocab_size)
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(self.vocab_size, embedding_dim)
        self.target_embeddings = nn.Embedding(len(families)+1, embedding_dim)
        self.rnn = nn.LSTM(input_size=2*embedding_dim, hidden_size=hidden_dim, batch_first=True, num_layers=layers)
        self.out = nn.Linear(hidden_dim, self.vocab_size)
    
    
    def forward(self, 
                token_ids, target_class,
                verbose = 0
            ):
        token_ids = token_ids.to(next(self.parameters()).device)
        target_class = target_class.to(next(self.parameters()).device)
        target_class = target_class.unsqueeze(1).expand(-1, token_ids.size(1))
        vocab_embeddings = self.embedding(token_ids)
        target_embeddings = self.target_embeddings(target_class)
        embeddings = cat((vocab_embeddings, target_embeddings), dim=2)
        hidden_state, _ = self.rnn(embeddings)
        out = self.out(hidden_state).to("cpu")
        
        print(f"""
              token_ids ({token_ids.shape}) \n
              target_class ({target_class.shape} \n
              {target_embeddings.shape}, {target_embeddings.shape} \n
              embeddings: ({embeddings.shape}) \n
              hidden_state, _ ({hidden_state.shape}) \n
              out ({out.shape}) 
            """) if verbose > 0 else None
        
        return out

    def evaluate(self, token_ids, target_class, w):
        null_set = full(target_class.shape, 3, dtype=int32)
        
        unconditional = self.forward(token_ids=token_ids, target_class=null_set)        
        conditional = self.forward(token_ids=token_ids, target_class=target_class)
        log_p_tilde = (1 + w) * log_softmax(conditional, dim=-1) - w * log_softmax(unconditional, dim=-1)        
        return log_p_tilde
    