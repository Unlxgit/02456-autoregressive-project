import torch
import torch.nn.functional as F
from src.protgen.utils.utils import *
from src.protgen.models import ClassifierFreeGuided
from src.protgen.data import total_tokens, FAMILIES
from config.config import *
import csv

# We must never generate the first two tokens
BLOCKED_TOKENS = [0, 1]

def CFG_generator(model, family, w, max_sequence_length):
    sequence = [1]

    with torch.no_grad():
        for i in range(max_sequence_length):
            tokens = torch.tensor([sequence], dtype=torch.long)
            family_tensor = torch.tensor([family], dtype=torch.int32)

            # One call with the family, one with the null label, then mix with w
            scores = model.evaluate(tokens, family_tensor, w)[:, -1, :].squeeze(0)
            scores[BLOCKED_TOKENS] = float("-inf")
            output_probabilities = F.softmax(scores, dim=0)
            token_prediction = torch.multinomial(output_probabilities, num_samples=1).item()

            if token_prediction == 2:
                print("End of sequence")
                break

            sequence.append(token_prediction)

        stripped_seq = sequence[1:]
        string = ""
        for token in stripped_seq:
            string += decode_dict[token]

        print(string)
        print(f"Sequence length {len(stripped_seq)}")
        return string

def generate_sequences(model, family, w, n, max_sequence_length=129):
    sequences = []
    for _ in range(n):
        sequences.append(CFG_generator(model, family, w, max_sequence_length))

    path = f"results/sequences/classifier_free_family{family}_w{w}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        for sequence in sequences:
            writer.writerow([sequence])
    return sequences

model = ClassifierFreeGuided(
    vocab_size=total_tokens,
    embedding_dim=LSTM_CLASSIFIER_FREE_EMD,
    hidden_dim=LSTM_CLASSIFIER_FREE_DIM,
    layers=LSTM_CLASSIFIER_FREE_LAYERS,
    families=FAMILIES,
)
model = load_frozen_model(
    model,
    torch.load("models/best_classifier_free_guided.pt", weights_only=True, map_location=torch.device("cpu")),
)

# predictions = generate_sequences(model, family=1, w=1, n=50)
