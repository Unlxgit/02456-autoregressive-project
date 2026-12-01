import torch
import pandas as pd

from src.protgen.data import FAMILIES, total_tokens
from src.protgen.models import LSTM, ClassifierGuidedClassifier
from src.protgen.utils.utils import load_frozen_model

VOCAB = {token: index for index, token in enumerate(total_tokens)}

# Load data
df = pd.read_csv("results/eval/classifier_guided_lambda_sweep/eval.csv")
valid = df[df["valid"]].reset_index(drop=True)
sequences = valid["sequence"].tolist()

# Get weights and the specific config from weights
weights = torch.load("models/best_Classifier.pt", weights_only=True, map_location="cpu")
vocab_size, embedding_dim = weights["frozen_model.embedding.weight"].shape
hidden_dim = weights["out.weight"].shape[1]
layers = sum(1 for key in weights if key.startswith("frozen_model.rnn.weight_ih_l"))

# Load model
classifier = ClassifierGuidedClassifier(LSTM(embedding_dim, hidden_dim, layers, vocab_size))
classifier = load_frozen_model(classifier, weights)

# create tokens tensor
lengths = torch.tensor([len(sequence) for sequence in sequences])
tokens = torch.zeros(len(sequences), int(lengths.max()) + 1, dtype=torch.long)
tokens[:, 0] = VOCAB["<BOS>"]

for row, sequence in enumerate(sequences):
    tokens[row, 1:len(sequence) + 1] = torch.tensor([VOCAB[s] for s in sequence])

# run the classifier
probabilities = pd.DataFrame(
    classifier.family_probs(tokens, lengths).numpy(),
    columns=list(FAMILIES)
)
