import copy
import torch 
import torch.nn.functional as F
from src.protgen.data import ProteinDataset, FAMILIES, total_tokens
from src.protgen.models import LSTM, ClassifierGuidedClassifier 
from src.protgen.utils.utils import load_frozen_model
from config.config import *
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=LEARNING_RATE)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--run-dir", type=Path, default=Path("runs/classifierGuided"))
args = parser.parse_args()

args.run_dir.mkdir(parents=True, exist_ok=True)

# Frozen Model 
model_generator = LSTM(LSTM_EMBEDDING_SIZE, LSTM_HIDDEN_DIM, LSTM_LAYERS, VOCAB_SIZE)
model_generator_frozen = load_frozen_model(model_generator, torch.load("models/best_lstm.pt", weights_only=True))

# classifier
model_classifier = ClassifierGuidedClassifier(model_generator_frozen).to(DEVICE)


#Optimizer
optimizer = torch.optim.AdamW(model_classifier.parameters(), lr=args.lr)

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
    correct_over_index = [0] * 129
    total_sequences_over_index = [0] * 129
    for input_tokens, target_tokens, target_class, _ in dataloader:
        pred = model(input_tokens)
        target_class = build_class_target(target_tokens, target_class)
        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_class.reshape(-1) 
        valid_targets_flat = flat_target != -1
        valid_targets = target_class != -1

        print(valid_targets.shape, flat_target.shape, flat_pred.shape)
        

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets_flat] == flat_target[valid_targets_flat]).sum().item()
        total_tokens += valid_targets_flat.sum().item()

        correct_preds = (pred.argmax(dim=-1) == target_class) & valid_targets

        for i in range(129):
            correct_over_index[i] += (correct_preds[:, i]).sum().item()
            total_sequences_over_index[i] += valid_targets[:, i].sum().item()

    mean_loss = total_loss / total_tokens
    return mean_loss, total_correct / total_tokens, correct_over_index, total_sequences_over_index



report_scores = [
    f"AdamW learning rate: {args.lr}",
    f"Epochs: {args.epochs}",
    "",
]

best_val_loss = float("inf")
best_model_state = None

print("Starting training...")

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
    

    mean_training_loss = training_loss / len(train_loader)
    val_loss, val_accuracy, _, _ = evaluate(model_classifier, val_loader)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model_classifier.state_dict())
        torch.save(best_model_state, args.run_dir / "best_Classifier.pt")


    #Print progress and loss
    line = (f"Epoch {epoch + 1} | train loss {mean_training_loss:.4f} | " f"val loss {val_loss:.4f} | val accuracy {val_accuracy:.1%}")
    print(line)
    report_scores.append(line)


model_classifier.load_state_dict(best_model_state)
test_loss, test_accuracy, correct_over_index, total_sequences_over_index = evaluate(model_classifier, test_loader)

print(f"\nbest val loss: {best_val_loss:.4f}")
print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")
print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")

report_scores.extend(["", f"Best validation loss: {best_val_loss}"])

filename = (f"results_dim{args.dim}_embed{args.embed}_" f"lr{args.lr}_epochs{args.epochs}.txt")
report_path = args.run_dir / filename
report_path.write_text("\n".join(report_scores) + "\n", encoding="utf-8")
print(f"Saved report to {report_path}")
print( "Correct over index:", correct_over_index)
print( "Total sequences over index:", total_sequences_over_index)
plt.figure(figsize=(10, 5))
plt.plot(range(129), np.array(correct_over_index) / np.array(total_sequences_over_index))
plt.xlabel("Token Index")
plt.ylabel("Accuracy")
plt.title("Accuracy of Classifier as Information about Protein Increases")
plt.tight_layout()
plt.savefig("results/plots/correct_predictions_over_index.png")