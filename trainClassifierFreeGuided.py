import copy
import torch 
import torch.nn.functional as F
from src.protgen.data import total_tokens
from src.protgen.models import ClassifierFreeGuided
from config.config import *
import random
import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=LSTM_CLASSIFIER_FREE_LEARNING_RATE)
parser.add_argument("--embed", type=int, default=LSTM_CLASSIFIER_FREE_EMD)
parser.add_argument("--dim", type=int, default=LSTM_CLASSIFIER_FREE_DIM)
parser.add_argument("--layers", type=int, default=LSTM_CLASSIFIER_FREE_LAYERS)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--run-dir", type=Path, default=Path("runs/classifierFreeGuided"))
args = parser.parse_args()

args.run_dir.mkdir(parents=True, exist_ok=True)



#Model 
model = ClassifierFreeGuided(
    vocab_size=total_tokens, embedding_dim=args.embed, 
    hidden_dim=args.dim, layers=args.layers,
    families=FAMILIES
).to(DEVICE)

#Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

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
    
    for input_tokens, target_tokens, target_class, _ in dataloader:
        pred = model.evaluate(input_tokens, target_class)

        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_tokens.reshape(-1) 
        valid_targets = flat_target != -1
        

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets]).sum().item()
        total_tokens += valid_targets.sum().item()

    
    mean_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens
    return mean_loss, accuracy, correct_over_index, total_sequences_over_index

report_scores = [
    f"Hidden dimension: {args.dim}",
    f"Hidden layers: {args.layers}",
    f"Embedding size: {args.embed}",
    f"AdamW learning rate: {args.lr}",
    f"Epochs: {args.epochs}",
    "",
]

print(f"Starting training on device {DEVICE}")


best_val_loss = float("inf")
best_model_state = None


for epoch in range(args.epochs):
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

    if mean_validation_loss < best_val_loss:
        best_val_loss = mean_validation_loss
        best_model_state = copy.deepcopy(model.state_dict())
        torch.save(best_model_state, args.run_dir / "best_classifier_free_guided.pt")


    #Print progress and loss
    line = (f"Epoch {epoch + 1} | train loss {mean_training_loss:.4f} | " f"val loss {mean_validation_loss:.4f}")
    print(line)
    report_scores.append(line)


model.load_state_dict(best_model_state)
test_loss, test_accuracy, correct_over_index, total_sequences_over_index = evaluate(model, test_loader)

print(f"\nbest val loss: {best_val_loss:.4f}")
print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")

print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")

report_scores.extend(["", f"Best validation loss: {best_val_loss}"])

filename = (f"results_dim{args.dim}_embed{args.embed}_" f"lr{args.lr}_epochs{args.epochs}.txt")
report_path = args.run_dir / filename
report_path.write_text("\n".join(report_scores) + "\n", encoding="utf-8")
print(f"Saved report to {report_path}")