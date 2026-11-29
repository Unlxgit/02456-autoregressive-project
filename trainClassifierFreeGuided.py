import copy
import torch 
import torch.nn.functional as F
import matplotlib.pyplot as plt
from src.protgen.data import total_tokens
from src.protgen.models import ClassifierFreeGuided
from config.config import *
import random
import numpy as np


#Model 
model = ClassifierFreeGuided(
    vocab_size=total_tokens, embedding_dim=LSTM_EMBEDDING_SIZE, 
    hidden_dim=LSTM_HIDDEN_DIM, layers=LSTM_CLASSIFIER_FREE_LAYERS,
    families=FAMILIES
)

#Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

def compute_loss(model, input, target, target_class):
    raw_prediction = model(input, target_class)    
    return F.cross_entropy(
                            raw_prediction.reshape(-1, raw_prediction.size(-1)),    #Reshapes to (B*129, vocab_size)
                            target.reshape(-1),                                     # Reshaped to (B*129,)
                            ignore_index=-1                                         # Skips positions after the end
                           )

@torch.no_grad()
def evaluate(model , dataloader):
    "Computes loss and different metrics such as accuracy"

    #Put model into eval mode
    model.eval()
    total_loss, total_correct, total_tokens = 0, 0, 0
    correct_over_index = [0] * 129
    total_sequences_over_index = [0] * 129
    for input_tokens, target_tokens, target_class, _ in dataloader:
        pred = model.evaluate(input_tokens, target_class)

        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_tokens.reshape(-1) 
        valid_targets = flat_target != -1
        

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets]).sum().item()
        total_tokens += valid_targets.sum().item()
        for i in range(129):
            correct_over_index[i] += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets])[i].sum().item()
            total_sequences_over_index[i] += valid_targets.sum().item()
    
    mean_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens
    return mean_loss, accuracy, correct_over_index, total_sequences_over_index

best_val_loss = float("inf")
best_model_state = None

for epoch in range(EPOCHS):
    model.train()
    training_loss = 0

    for input_tokens, target_tokens, target_class, _ in train_loader:
        if random.random() < 0.2:
            # the null class is indexed at the end, len(FAMILIES)
            target_class = torch.full(target_class.shape, len(FAMILIES), dtype=torch.int32)
        loss = compute_loss(model, input_tokens, target_tokens, target_class)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        training_loss += loss.item()
    

    #Set model to eval 
    model.eval()

    validation_loss = 0

    with torch.no_grad():
        for input_tokens, target_tokens, target_class, _ in val_loader:
            loss = compute_loss(model, input_tokens, target_tokens, target_class)
            validation_loss += loss.item()


    mean_training_loss = training_loss / len(train_loader)
    mean_validation_loss = validation_loss / len(val_loader)

    if validation_loss < best_val_loss:
        best_val_loss = validation_loss
        best_model_state = copy.deepcopy(model.state_dict())
        torch.save(best_model_state, "models/best_classifier_free_guided.pt")


    print(f"epoch {epoch}  train loss {mean_training_loss}  val loss {mean_validation_loss}")


model.load_state_dict(best_model_state)
test_loss, test_accuracy, correct_over_index, total_sequences_over_index = evaluate(model, test_loader)

print(f"\nbest val loss: {best_val_loss:.4f}")
print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")

print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")
plt.figure(figsize=(10, 5))
plt.plot(range(129), np.array(correct_over_index) / np.array(total_sequences_over_index))
plt.xlabel("Token Index")
plt.ylabel("Accuracy")
plt.title("Accuracy of Classifier as Information about Protein Increases")
plt.savefig("results/plots/correct_predictions_over_index.png")