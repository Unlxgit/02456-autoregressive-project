import torch 
import torch.nn as nn
from utils import windowed_batch


class LSTM(nn.Module):
    def __init__(self, embedding_dim = 8, hidden_dim = 32, vocab_size = 23):
        super().__init__()
        #Embedding of tokens
        self.padding_value = 0
        self.vocab_size = len(vocab_size)
        self.embedding = nn.Embedding(self.vocab_size, embedding_dim)
        self.rnn = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_dim, batch_first=True,)
        self.out = nn.Linear(hidden_dim, self.vocab_size)

    
    def forward(self, token_ids):
        print(token_ids.shape)
        embeddings = self.embedding(token_ids)
        hidden_state, _ = self.rnn(embeddings)
        out = self.out(hidden_state)
        return out


    