import torch.nn as nn
from utils import windowed_batch, load_frozen_model
from src.protgen.models.lstm import LSTM


class ClassifierGuidedClassifier(nn.Module):
    def __init__(self, frozen_model: LSTM, output_dim = 3):
        super().__init__()
        self.frozen_model = frozen_model
        self.output_dim = output_dim
        self.out = nn.Linear(frozen_model.hidden_dims, self.output_dim)

    
    def forward(self, token_ids):
        embeddings = self.frozen_model.embedding(token_ids)
        hidden_state, _ = self.frozen_model.rnn(embeddings)
        out = self.out(hidden_state)
        return out