import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from config.config import *
from src.protgen.models import LSTM

def compute_loss(model, input, target):
    raw_prediction = model(input)
    return F.cross_entropy(
        raw_prediction.reshape(-1, raw_prediction.size(-1)),
        target.reshape(-1),
        ignore_index=-1,
    )

#Various configurations for the LSTM model: (hidden_dim, LSTM layers)
configs = [
    (256, 2),
    (512, 2),
    (256, 3),
]

curves = {}
for hidden, layers in configs:
    model = LSTM(LSTM_EMBEDDING_SIZE, hidden, layers, VOCAB_SIZE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LEARNING_RATE)
    val_losses = []

    for epoch in range(EPOCHS):
        model.train()
        for input_tokens, target_tokens, _, _ in train_loader:
            loss = compute_loss(model, input_tokens, target_tokens)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0
        with torch.no_grad():
            for input_tokens, target_tokens, _, _ in val_loader:
                validation_loss += compute_loss(model, input_tokens, target_tokens).item()
        mean_validation_loss = validation_loss / len(val_loader)
        val_losses.append(mean_validation_loss)
        print(f"hidden {hidden}  layers {layers}  epoch {epoch}  val loss {mean_validation_loss:.4f}")

    curves[(hidden, layers)] = val_losses

for (hidden, layers), losses in curves.items():
    plt.plot(range(1, EPOCHS + 1), losses, label=f"hidden {hidden}, layers {layers}")

plt.xlabel("epoch")
plt.ylabel("validation loss")
plt.legend()
plt.tight_layout()
plt.savefig("results/lstm_val_loss.png")
plt.show()