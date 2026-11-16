
import torch.nn as nn
from utils import windowed_batch, load_frozen_model
from src.protgen.models.lstm import LSTM
from protgen.models.lstmClassifierGuidedClassifier import ClassifierGuidedClassifier


class ClassifierGuidedPredic(nn.Module):
    def __init__(self, generator: LSTM, classifier: ClassifierGuidedClassifier):
        super().__init__()
        self.generator = generator
        self.classifier = classifier

    
    def forward(self, token_ids, target):
        # implement forward pass
        
