import torch
import torch.nn.functional as F
from src.protgen.utils.utils import *
from src.protgen.models import LSTM
from src.protgen.data import total_tokens
from config.config import *
from src.protgen.data.make_data import ProteinDataset
import csv
import os

#Generates a single protein sequence from the best trained MLP model:
def LSTM_generator(model, weights, max_sequence_length):

    model = load_frozen_model(model, weights)

    #Start sequence with padding and bos token
    sequence = [1]
    
    with torch.no_grad():
        for i in range (max_sequence_length):
            #Get last 3 tokens from current sequence, extract logits from model and convert to probabilities with softmax to allow sampling
            input = torch.tensor([sequence], dtype=torch.long)
            model_logits = model(input)[:, -1, :]

            output_probabilities = F.softmax(model_logits, dim=1).squeeze(0)
            token_prediction = torch.multinomial(output_probabilities, num_samples=1).item()

            #Stop if the model predict EOS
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

#Generates n protein sequences from the best trained MLP model and saves to a CSV file:
def generate_sequences(model, weights, n, max_sequence_length=129):
    sequences = []
    for _ in range(n):
        sequences.append(LSTM_generator(model, weights, max_sequence_length))

    path = "results/sequences/lstm_generated_sequences.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        for sequence in sequences:
            writer.writerow([sequence])
    return sequences


#Calling the functions: 
model = LSTM(LSTM_EMBEDDING_SIZE, LSTM_HIDDEN_DIM, LSTM_LAYERS, VOCAB_SIZE)
weights = torch.load("models/best_lstm.pt", weights_only=True, map_location=torch.device("cpu"))
predictions = generate_sequences(model, weights, 50) #n=50 here