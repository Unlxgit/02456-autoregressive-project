from torch import nn
from ..utils.utils import windowed_batch
import torch


class LSTM(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, layers, vocab_size):
        super().__init__()
        #Embedding of tokens
        self.padding_value = 0
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim)
        self.rnn = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_dim, batch_first=True, num_layers=layers)
                                 
        self.out = nn.Linear(hidden_dim, self.vocab_size)

    
    def forward(self, token_ids):
        token_ids = token_ids.to(next(self.parameters()).device)
        embeddings = self.embedding(token_ids)
        hidden_state, _ = self.rnn(embeddings)
        out = self.out(hidden_state)
        return out.to("cpu")


    