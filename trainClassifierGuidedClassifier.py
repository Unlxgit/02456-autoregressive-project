import copy
import torch 
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.protgen.data import ProteinDataset, FAMILIES, total_tokens
from src.protgen.models import LSTM, ClassifierGuidedClassifier 
from utils import load_frozen_model
from config import *


#Load data
train_data = ProteinDataset(path_to_data="data/train.csv")
val_data = ProteinDataset(path_to_data="data/val.csv")
test_data = ProteinDataset(path_to_data="data/test.csv")

# DataLoader
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# Frozen Model 
model_generator = LSTM(vocab_size=total_tokens, embedding_dim=LSTM_EMBEDDING_SIZE, hidden_dim=LSTM_HIDDEN_DIM)
model_generator_frozen = load_frozen_model(model_generator, torch.load("models/best_lstm.pt", weights_only=True))


# classifier
model_classifier = ClassifierGuidedClassifier(model_generator_frozen)


#Optimizer
optimizer = torch.optim.AdamW(model_classifier.parameters(), lr=LEARNING_RATE)

def compute_loss(model, input, target):
    raw_prediction = model(input)    
    return F.cross_entropy(
                            raw_prediction.reshape(-1, raw_prediction.size(-1)),    # Reshapes to (B*129, vocab_size)
                            target.reshape(-1),                                     # Reshaped to (B*129,)
                            ignore_index=-1                                         # Skips positions after the end
                           )

def build_class_target(target_tokens, target_class):
    target_class = target_class.unsqueeze(-1).expand(-1, 129) # (B) -> (B, 129)
    filter_tokens = target_tokens == -1
    target_class = target_class.masked_fill(filter_tokens, -1) # mask for end of sequence
    return target_class

@torch.no_grad()
def evaluate(model, dataloader):
    "Computes loss and different metrics such as accuracy"

    #Put model into eval mode
    model.eval()
    total_loss, total_correct, total_tokens = 0, 0, 0

    for input_tokens, target_tokens, target_class, _ in dataloader:
        pred = model(input_tokens)
        target_class = build_class_target(target_tokens, target_class)
        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_class.reshape(-1) 
        valid_targets = flat_target != -1
        

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets]).sum().item()
        total_tokens += valid_targets.sum().item()

    mean_loss = total_loss / total_tokens
    return mean_loss, total_correct / total_tokens

best_val_loss = float("inf")
best_model_state = None

for epoch in range(EPOCHS):
    model_classifier.train()
    training_loss = 0

    for input_tokens, target_tokens, target_class, _ in train_loader:
        target_class = build_class_target(target_tokens, target_class)

        loss = compute_loss(model_classifier, input_tokens, target_class)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        training_loss += loss.item()
    

    #Set model to eval 
    model_classifier.eval()

    validation_loss = 0

    with torch.no_grad():
        for input_tokens, target_tokens, target_class, _ in val_loader:
            target_class = build_class_target(target_tokens, target_class)
            loss = compute_loss(model_classifier, input_tokens, target_class)
            validation_loss += loss.item()


    mean_training_loss = training_loss / len(train_loader)
    mean_validation_loss = validation_loss / len(val_loader)

    if validation_loss < best_val_loss:
        best_val_loss = validation_loss
        best_model_state = copy.deepcopy(model_classifier.state_dict())
        torch.save(best_model_state, "models/best_classifier.pt")


    print(f"epoch {epoch}  train loss {mean_training_loss}  val loss {mean_validation_loss}")


model_classifier.load_state_dict(best_model_state)
test_loss, test_accuracy = evaluate(model_classifier, test_loader)

print(f"\nbest val loss: {best_val_loss:.4f}")
print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")
print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")
