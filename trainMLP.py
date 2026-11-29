import copy
import torch 
import torch.nn.functional as F
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader
from src.protgen.data import total_tokens
from src.protgen.models import MLP
from config.config import *
import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--dim", type=int, default=MLP_HIDDEN_DIM)
parser.add_argument("--lr", type=float, default=MLP_LEARNING_RATE)
parser.add_argument("--embed", type=int, default=MLP_EMBEDDING_SIZE)
parser.add_argument("--epochs", type=int, default=MLP_EPOCHS)
parser.add_argument("--run-dir", type=Path, default=Path("runs/mlp"))
args = parser.parse_args()

args.run_dir.mkdir(parents=True, exist_ok=False)

#Model 
model = MLP(embedding_dim=args.embed, hidden_dim=args.dim).to(DEVICE)

#Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

def compute_loss(model, input, target):
    raw_prediction = model(input)                                                   #Of size (B, 129, vocab_size)
    return F.cross_entropy(
                            raw_prediction.reshape(-1, raw_prediction.size(-1)),    #Reshapes to (B*129, vocab_size)
                            target.reshape(-1),                                     # Reshaped to (B*129,)
                            ignore_index=-1,                                         # Skips positions after the end
                           )

@torch.no_grad()
def evaluate(model , dataloader):
    "Computes loss and different metrics such as accuracy"

    #Put model into eval mode
    model.eval()
    total_loss, total_correct, total_tokens = 0, 0, 0

    for input_tokens, target_tokens, _, _ in dataloader:
        input_tokens = input_tokens.to(DEVICE)
        target_tokens = target_tokens.to(DEVICE)

        pred = model(input_tokens)

        flat_pred = pred.reshape(-1, pred.size(-1))
        flat_target = target_tokens.reshape(-1) 
        valid_targets = flat_target != -1

        total_loss += F.cross_entropy(flat_pred, flat_target, ignore_index=-1, reduction="sum").item()
        total_correct += (flat_pred.argmax(-1)[valid_targets] == flat_target[valid_targets]).sum().item()
        total_tokens += valid_targets.sum().item()

    mean_loss = total_loss / total_tokens
    return mean_loss, total_correct / total_tokens

report_scores = [
    f"Hidden dimension: {args.dim}",
    f"Embedding size: {args.embed}",
    f"AdamW learning rate: {args.lr}",
    f"Epochs: {args.epochs}",
    "",
]

best_val_loss = float("inf")
best_model_state = None

print(f"Starting training on device: {DEVICE}")

for epoch in range(args.epochs):
    model.train()
    training_loss = 0

    for input_tokens, target_tokens, _, _ in train_loader:
        input_tokens = input_tokens.to(DEVICE)
        target_tokens = target_tokens.to(DEVICE)

        loss = compute_loss(model, input_tokens, target_tokens)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        training_loss += loss.item()

    mean_training_loss = training_loss / len(train_loader)
    val_loss, val_accuracy = evaluate(model, val_loader)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model.state_dict())
        torch.save(best_model_state, args.run_dir / "best_MLP.pt")


    #Print progress and loss
    line = (f"Epoch {epoch + 1} | train loss {mean_training_loss:.4f} | " f"val loss {val_loss:.4f} | val accuracy {val_accuracy:.1%}")
    print(line)
    report_scores.append(line)


model.load_state_dict(best_model_state)
test_loss, test_accuracy = evaluate(model, test_loader)

print(f"\nbest val loss: {best_val_loss:.4f}")
print(f"test loss:     {test_loss:.4f}")
print(f"test accuracy: {test_accuracy:.1%}")
print(f"test perplexity: {torch.exp(torch.tensor(test_loss)):.2f}")

report_scores.extend(["", f"Best validation loss: {best_val_loss}"])

filename = (f"results_dim{args.dim}_embed{args.embed}_" f"lr{args.lr}_epochs{args.epochs}.txt")
report_path = args.run_dir / filename
report_path.write_text("\n".join(report_scores) + "\n", encoding="utf-8")
print(f"Saved report to {report_path}")