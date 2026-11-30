from torch import nn, full, int32, arange, tensor, log_softmax, stack

from config.config import DEVICE
from ..utils.utils import windowed_batch, load_frozen_model
from src.protgen.models.lstm import LSTM
import numpy as np

class ClassifierGuidedClassifier(nn.Module):
    def __init__(self, frozen_model: LSTM, output_dim = 3):
        super().__init__()
        self.frozen_model = frozen_model
        self.output_dim = output_dim
        self.out = nn.Linear(frozen_model.hidden_dim, self.output_dim)

    
    def forward(self, token_ids):
        token_ids = token_ids.to(next(self.parameters()).device)
        embeddings = self.frozen_model.embedding(token_ids)
        hidden_state, _ = self.frozen_model.rnn(embeddings)
        return self.out(hidden_state).to("cpu")

    def family_probs(self, token_ids, lengths):
        logits = self.forward(token_ids)
        probs = []
        for i in range(len(lengths)):
            last_position = lengths[i]
            scores = logits[i, last_position]
            probs.append(scores.softmax(dim=0))
        return stack(probs)

    def evaluate(self, token_ids, targets):
        # we basically need to expand the token_ids by trying out the next 23 possible tokens and getting the class predictions for each of them
        # this is crazy inefficient as we would have to do 129 * 23 extra calculations per sequence if we expand all options
        # if we somehow manage to reuse the hidden state from the previous generation than we save lots of complexity

        DEVICE = next(self.parameters()).device
        token_ids = token_ids.to(DEVICE)
        targets = targets.to(DEVICE)
    
        
        h_i, c_i = None, None
        predictions = [] # (sequence_length, (b, 1, vocab_size))
        for i in range(token_ids.shape[1]):
            token_step = token_ids[:, i:i+1]

            x, (h_i, c_i) = self.get_next_token_probs(token_step, targets, h_i, c_i)
            predictions.append(x)
            
        # stack predictions along the second dimension (time steps)
        return tensor(np.array(predictions)).squeeze(2).permute(1, 0, 2)

    def get_next_token_probs(self, tokens, targets, h_i=None, c_i=None): # tokens of shape (batch_size, 1)
        # run the next token prediction for one step only
        tokens = tokens.to(next(self.parameters()).device)
        targets = targets.to(next(self.parameters()).device)
        embeddings = self.frozen_model.embedding(tokens)
        preped_embeddings = []
        for embedding_value in range(self.frozen_model.vocab_size):
            input = full((tokens.shape[0],1), embedding_value, dtype=int32).to(next(self.parameters()).device)
            preped_embeddings.append(self.frozen_model.embedding(input))

        if h_i is not None: 
            _, (h_i, c_i) = self.frozen_model.rnn(embeddings, (h_i, c_i))
        else: 
            _, (h_i, c_i) = self.frozen_model.rnn(embeddings)

        target_accuracy = [] # [[batch_size] * vocab_size] dims (vocab_size, batch_size)
        for embedding_value in preped_embeddings:

            hidden_state, _ = self.frozen_model.rnn(embedding_value, (h_i, c_i))
            out = self.out(hidden_state).log_softmax(dim=-1)
            target_accuracy.append(out[arange(tokens.shape[0]), 0, targets].to("cpu"))

        # return shape here needs to be (b, 1, vocab_size)
        return tensor(np.array(target_accuracy)).unsqueeze(0).permute(2, 0, 1), (h_i, c_i)
