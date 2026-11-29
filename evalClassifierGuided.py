import copy
import torch 
torch.set_default_device('cuda' if torch.cuda.is_available() else 'cpu')
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.protgen.data import ProteinDataset, FAMILIES, total_tokens
from src.protgen.models import LSTM, ClassifierGuidedClassifier, ClassifierGuided
from src.protgen.utils.utils import load_frozen_model
from config import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


test_data = ProteinDataset(path_to_data="data/test.csv")

test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)


# Frozen Model 
model_generator = LSTM(vocab_size=total_tokens, embedding_dim=LSTM_EMBEDDING_SIZE, hidden_dim=LSTM_HIDDEN_DIM)
model_generator_frozen = load_frozen_model(model_generator, torch.load(LSTM_MODEL_PATH, weights_only=True))


# classifier
model_classifier = ClassifierGuidedClassifier(model_generator_frozen)
model_classifier = load_frozen_model(model_classifier, torch.load(CLASSIFIER_GUIDED_MODEL_PATH, weights_only=True))

# classifier guided
model_classifier_guided = ClassifierGuided(model_generator_frozen, model_classifier).to(Device)


@torch.no_grad()
def evaluate(model , dataloader):
    "Computes loss and different metrics such as accuracy"

    #Put model into eval mode
    model.eval()
    total_loss, total_correct, total_tokens = 0, 0, 0

    for input_tokens, target_tokens, target_class, _ in dataloader:
        pred = model(input_tokens, target_class)

        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_tokens.reshape(-1) 
        valid_targets = flat_target != -1
        

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets]).sum().item()
        total_tokens += valid_targets.sum().item()

    mean_loss = total_loss / total_tokens
    return mean_loss, total_correct / total_tokens


test_loss, test_accuracy = evaluate(model_classifier_guided, test_loader)

print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")
print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")
