import torch
import torch.nn.functional as F
from src.protgen.utils.utils import *
from src.protgen.models import LSTM, ClassifierGuidedClassifier, ClassifierGuided
from src.protgen.data import total_tokens
from config.config import *
from src.protgen.data.make_data import ProteinDataset
import pandas as pd
import matplotlib.pyplot as plt
import csv
import os
  
# Generates one protein steered toward a chosen family:
def LSTM_generator(model, family, lambda_, max_sequence_length, sequence=None):
    sequence = [1] if sequence is None else list(sequence)
    start_index = len(sequence) - 1
    with torch.no_grad():
        model.eval()
        # rebuilding the generator and classifier to move over sequence length and store hidden states to reduce complexity

        h_gen, c_gen = None, None
        h_cls, c_cls = None, None
        for i in range(start_index, max_sequence_length):
            # LSTM score for the sequence written so far
            tokens = torch.tensor([[sequence[-1]]], dtype=torch.long)
            family_tensor = torch.tensor([family], dtype=torch.int32)

            return_cls, (h_cls, c_cls) = model.classifier.get_next_token_probs(tokens, family_tensor, h_cls, c_cls)
            
            embeddings_gen = model.generator.embedding(tokens.to(model.generator.embedding.weight.device))
            if h_gen is None:
                lstm_gen, (h_gen, c_gen) = model.generator.rnn(embeddings_gen)
            else:
                lstm_gen, (h_gen, c_gen) = model.generator.rnn(embeddings_gen, (h_gen, c_gen))
            return_gen = model.generator.out(lstm_gen).log_softmax(dim=-1).to("cpu")


            class_scores = (return_gen + lambda_ * return_cls.to("cpu"))[0, -1, :]

            output_probabilities = F.softmax(class_scores)
            token_prediction = torch.multinomial(output_probabilities, num_samples=1).item()

            # Stop if the model predicts EOS
            if token_prediction == 2:
                print("End of sequence")
                break

            sequence.append(token_prediction)
        

        #Decoding the sequence: 
        stripped_seq = sequence[1:]

        string = ""
        for token in stripped_seq:
            string += decode_dict[token]

        print(string)
        print(f"Sequence length {len(stripped_seq)}")

        return string

# Generates n sequences and saves them to a CSV file:
def generate_sequences(model, family, lambda_, n, max_sequence_length=129, partial_sequence_length=None):
    sequences = []
    sample_sequences = []
    if partial_sequence_length:
        while len(sample_sequences) < n:
            for input_tokens, target_tokens, target_class, _ in val_loader:
                for idx, class_ in enumerate(target_class):
                    if len(sample_sequences) >= n:
                        break
                    if class_ != family:
                        continue
                    partial_sequence = input_tokens[idx, :partial_sequence_length].tolist()
                    if partial_sequence[-1] in [0, 1, 2]:
                        continue
                    sample_sequences.append(partial_sequence)
                if len(sample_sequences) >= n:
                    break

    for i in range(n):
        if partial_sequence_length:
            sequences.append(LSTM_generator(model, family, lambda_, max_sequence_length, sequence=sample_sequences[i]))
        else:
            sequences.append(LSTM_generator(model, family, lambda_, max_sequence_length))

    return sequences

lstm = LSTM(LSTM_EMBEDDING_SIZE, LSTM_HIDDEN_DIM, LSTM_LAYERS, VOCAB_SIZE)

#loading the frozen LSTM model
lstm = load_frozen_model(
    lstm,
    torch.load(LSTM_MODEL_PATH, weights_only=True, map_location=DEVICE),
).to(DEVICE)

classifier = ClassifierGuidedClassifier(lstm)
classifier = load_frozen_model(
    classifier,
    torch.load(CLASSIFIER_GUIDED_MODEL_PATH, weights_only=True, map_location=DEVICE),
).to(DEVICE)

model = ClassifierGuided(lstm, classifier)


def analyze_sequences(families=[0, 1, 2], lambdas=[0.0, 0.25, 0.5, 1, 2, 4], n=25):
    settings_map = {}
    for family in families:
        for lambda_ in lambdas:
            predictions = generate_sequences(model, family=family, lambda_=lambda_, n=n)
            settings_map[(family, lambda_)] = predictions
    # Save the results to a CSV file
    tmp = []
    for (family, lambda_), sequences in settings_map.items():
        for sequence in sequences:
            tmp.append({
                "family": family,
                "lambda": lambda_,
                "sequence": sequence
            })
    tmp = pd.DataFrame(tmp)
    tmp.to_csv("results/sequences/classifier_guided_sequences.csv", index=False)

# analyze_sequences()

# analyze the generated sequences. We want to probably plot how for each protein family makes sense on average. 


def plot_family_analysis(csv_path_fold_results="results/eval/classifier_guided_sequences/eval.csv"):
    df_fold_results = pd.read_csv(csv_path_fold_results)

    # we do a bar plot were we group by lambda and subgroup by family so pairs of 3 bars for each lambda and average over mean_plddt
    grouped = df_fold_results.groupby(["lambda", "family"])["mean_plddt"].mean().unstack()
    grouped.plot(kind="bar", figsize=(10, 6), title="Average mean_plddt per Family and Lambda")
    plt.xlabel("Lambda")
    plt.ylabel("Average mean_plddt")
    plt.legend(title="Family")
    plt.tight_layout()
    plt.savefig("classifier_guided_sequences.png")

# plot_family_analysis()
