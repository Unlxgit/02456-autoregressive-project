import torch
from src.protgen.data import ProteinDataset, total_tokens, FAMILIES
from torch.utils.data import DataLoader
from src.protgen.models import LSTM
from src.protgen.models import MLP

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# General
BATCH_SIZE = 32
EPOCHS = 10
VOCAB = {token: index for index, token in enumerate(total_tokens)}
VOCAB_SIZE = len(total_tokens)

# LSTM
LSTM_EMBEDDING_SIZE = 40
LSTM_HIDDEN_DIM = 512
LSTM_LAYERS = 2
LSTM_LEARNING_RATE = 1e-3
LSTM_EPOCHS = 25
LSTM_MODEL_PATH = "models/best_LSTM.pt"

# ClassifierGuidedClassifier
CLASSIFIER_GUIDED_LEARNING_RATE = 3e-4
CLASSIFIER_GUIDED_MODEL_PATH = "models/best_Classifier.pt"


# LSTM Classifier Free Parameters
LSTM_CLASSIFIER_FREE_DIM = 512
LSTM_CLASSIFIER_FREE_EMD = 40
LSTM_CLASSIFIER_FREE_LEARNING_RATE = 1e-2
LSTM_CLASSIFIER_FREE_DROP_RATE = 0.2
LSTM_CLASSIFIER_FREE_LAYERS = 3
LSTM_CLASSIFIER_FREE_EPOCHS = 20


# MLP
MLP_EMBEDDING_SIZE = 40
MLP_HIDDEN_DIM = 256
MLP_LEARNING_RATE = 1e-3
MLP_EPOCHS = 20
MLP_MODEL_PATH = "models/best_MLP.pt"

#Load data
train_data = ProteinDataset(path_to_data="data/train.csv")
val_data = ProteinDataset(path_to_data="data/val.csv")
test_data = ProteinDataset(path_to_data="data/test.csv")

# DataLoader
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

