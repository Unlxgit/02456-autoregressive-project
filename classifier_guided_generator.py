import torch
import torch.nn.functional as F
from src.protgen.utils.utils import *
from src.protgen.models import LSTM, ClassifierGuidedClassifier, ClassifierGuided
from src.protgen.data import total_tokens
from config.config import *
from src.protgen.data.make_data import ProteinDataset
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
            
            # scores = model(tokens, family_tensor, lambda_)[:, -1, :].squeeze(0)
            embeddings_gen = model.generator.embedding(tokens.to(model.generator.embedding.weight.device))
            embeddings_cls = model.classifier.frozen_model.embedding(tokens.to(model.classifier.frozen_model.embedding.weight.device))


            if h_gen is None:
                lstm_gen, (h_gen, c_gen) = model.generator.rnn(embeddings_gen)
                lstm_cls, (h_cls, c_cls) = model.classifier.frozen_model.rnn(embeddings_cls)
            else:
                lstm_gen, (h_gen, c_gen) = model.generator.rnn(embeddings_gen, (h_gen, c_gen))
                lstm_cls, (h_cls, c_cls) = model.classifier.frozen_model.rnn(embeddings_cls, (h_cls, c_cls))

            return_gen = model.generator.out(lstm_gen).log_softmax(dim=-1)
            return_cls = model.classifier.out(lstm_cls)

            class_scores = (return_gen + lambda_ * return_cls).to("cpu")[0, -1, :]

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
    if partial_sequence_length:
        path = f"results/sequences/classifier_guided_family{family}_lambda{lambda_}_partial_sequence_length{partial_sequence_length}.csv"
    else: 
        path = f"results/sequences/classifier_guided_family{family}_lambda{lambda_}.csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        for sequence in sequences:
            writer.writerow([sequence])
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

predictions = generate_sequences(model, family=0, lambda_=0.25, n=25) #family=1 is HPr and lamda=5 

# superseded by sweep_classifier_guided.py; these run on import
# predictions = generate_sequences(model, family=0, lambda_=0.25, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=0, lambda_=0.5, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=0, lambda_=1, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=0, lambda_=2, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=0, lambda_=4, n=25) #family=1 is HPr and lamda=5 
#
#
# predictions = generate_sequences(model, family=1, lambda_=0.25, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=1, lambda_=0.5, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=1, lambda_=1, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=1, lambda_=2, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=1, lambda_=4, n=25) #family=1 is HPr and lamda=5 
#
# predictions = generate_sequences(model, family=2, lambda_=0.25, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=2, lambda_=0.5, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=2, lambda_=1, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=2, lambda_=2, n=25) #family=1 is HPr and lamda=5 
# predictions = generate_sequences(model, family=2, lambda_=4, n=25) #family=1 is HPr and lamda=5
