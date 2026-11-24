from config.config import *
import torch 
from src.protgen.data import ProteinDataset, total_tokens
from torch.utils.data import DataLoader
from src.protgen.utils.utils import generator_function, load_frozen_model


# model_lstm
model_lstm = LSTM_MODEL
model_lstm = model_lstm.load_state_dict(torch.load(LSTM_MODEL_PATH, weights_only=True)).to(DEVICE)


# model_classifier_guided
# model_classifier = ClassifierGuidedClassifier(model_lstm)
# model_classifier = model_classifier.load_state_dict(torch.load("models/best_classifier.pt"))
# model_classifier_guided = ClassifierGuided(model_lstm, model_classifier).to(DEVICE)

# model_classifier_free_guided
# model_classifier_free_guided = ClassifierFreeGuided(vocab_size=total_tokens, embedding_dim=LSTM_EMBEDDING_SIZE, hidden_dim=LSTM_HIDDEN_DIM)
# model_classifier_free_guided = model_classifier_free_guided.load_state_dict(torch.load("models/best_classifier_free_guided.pt", weights_only=True))

# Test
# generator = load_frozen_model(model_lstm, torch.load("models/best_lstm.pt", weights_only=True))
# classifier = ClassifierGuidedClassifier(generator)


sequences = generator_function(model_lstm)
print(sequences)


def family_prob():
    # Calculate the probability for a family
    # Apply the classifier on the tokens, will give prob
    pass
























