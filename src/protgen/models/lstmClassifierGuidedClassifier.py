from torch import nn, full, int32, arange, tensor, log_softmax, stack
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
        embeddings = self.frozen_model.embedding(token_ids)

        # prepare embedding to avoid recreation
        preped_embeddings = []
        for embedding_value in range(self.frozen_model.vocab_size):
            input = full((token_ids.shape[0],1), embedding_value, dtype=int32).to(DEVICE)
            preped_embeddings.append(self.frozen_model.embedding(input))

        _, (h_i, c_i) = self.frozen_model.rnn(embeddings[:, 0:1])
        predictions = []
        for i in range(token_ids.shape[1]):

            if i != 0: 
                _, (h_i, c_i) = self.frozen_model.rnn(embeddings[:, i:i+1], (h_i, c_i))

            target_accuracy = []
            for embedding_value in preped_embeddings:

                hidden_state, _ = self.frozen_model.rnn(embedding_value, (h_i, c_i))
                out = self.out(hidden_state).log_softmax(dim=-1)
                
                target_accuracy.append(out[arange(token_ids.shape[0]), 0, targets].to("cpu"))
            predictions.append(target_accuracy)

        return tensor(np.array(predictions)).permute(2, 0, 1)

    def get_next_token_probs(self, token_id, lengths, h_i=None, c_i=None):
