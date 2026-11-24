
import torch.nn as nn
from ..utils.utils import windowed_batch, load_frozen_model
from .lstm import LSTM
from .lstmClassifierGuidedClassifier import ClassifierGuidedClassifier


class ClassifierGuided(nn.Module):
    def __init__(self, generator: LSTM, classifier: ClassifierGuidedClassifier):
        super().__init__()
        self.generator = generator
        self.classifier = classifier

    
    def forward(self, token_ids, targets, lambda_=5):
        token_ids = token_ids.to(next(self.parameters()).device)
        targets = targets.to(next(self.parameters()).device)
        classifier_pred = self.classifier.evaluate(token_ids, targets)
        generator_pred = self.generator(token_ids).log_softmax(dim=-1) # gets shape of (B, 129, vocab_size)
        return (generator_pred + lambda_ * classifier_pred).to("cpu")