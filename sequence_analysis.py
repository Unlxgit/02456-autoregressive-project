import torch
import pandas as pd

from src.protgen.data import FAMILIES, total_tokens
from src.protgen.models import LSTM, ClassifierGuidedClassifier
from src.protgen.utils.utils import load_frozen_model

VOCAB = {token: index for index, token in enumerate(total_tokens)}

def sequence_analysis(results_csv_path):
    # Load data
    df = pd.read_csv(results_csv_path)
    valid = df[df["valid"]].reset_index(drop=True)
    sequences = valid["sequence"].tolist()

    # Get weights and the specific config from weights
    weights = torch.load("models/best_Classifier.pt", weights_only=True, map_location="cpu")
    vocab_size, embedding_dim = weights["frozen_model.embedding.weight"].shape
    hidden_dim = weights["out.weight"].shape[1]
    layers = sum(1 for key in weights if key.startswith("frozen_model.rnn.weight_ih_l"))

    # Load model
    classifier = ClassifierGuidedClassifier(LSTM(embedding_dim, hidden_dim, layers, vocab_size))
    classifier = load_frozen_model(classifier, weights)

    # create tokens tensor
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    tokens = torch.zeros(len(sequences), int(lengths.max()) + 1, dtype=torch.long)
    tokens[:, 0] = VOCAB["<BOS>"]

    for row, sequence in enumerate(sequences):
        tokens[row, 1:len(sequence) + 1] = torch.tensor([VOCAB[s] for s in sequence])

    # run the classifier
    probabilities = pd.DataFrame(
        classifier.family_probs(tokens, lengths).numpy(),
        columns=list(FAMILIES)
    )
    
    # get the target_family_fraction and the mean plddt for each strength
    grouped_mean_plddt = valid.groupby(["strength", "target_family"])["mean_plddt"].mean().round(2).unstack()
    probabilities["predicted"] = probabilities.idxmax(axis=1)    
    probabilities["predicted_was_target"] = probabilities["predicted"] == valid["target_family"]
    grouped_frac_target = probabilities.groupby([valid["strength"], valid["target_family"]])["predicted_was_target"].mean().round(2).unstack()
    grouped_nearest_identity = valid.groupby(["strength", "target_family"])["nearest_identity"].median().round(2).unstack()
    
    return probabilities, grouped_mean_plddt, grouped_frac_target, grouped_nearest_identity

cg_probs, cg_mean_plddt, cg_frac_target, cg_nearest_identity = sequence_analysis("results/eval/classifier_guided_lambda_sweep/eval.csv")
cfg_probs, cfg_mean_plddt, cfg_frac_target, cfg_nearest_identity = sequence_analysis("results/eval/classifier_free_w_sweep/eval.csv")


import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
cg_frac_target.plot(ax=axes[0, 0], marker="o", title="classifier_guided, target family fraction")
cg_mean_plddt.plot(ax=axes[0, 1], marker="o", title="classifier_guided, mean pLDDT")
cg_nearest_identity.plot(ax=axes[0, 2], marker="o", title="classifier_guided, median nearest identity")
cfg_frac_target.plot(ax=axes[1, 0], marker="o", title="classifier_free, target family fraction")
cfg_mean_plddt.plot(ax=axes[1, 1], marker="o", title="classifier_free, mean pLDDT")
cfg_nearest_identity.plot(ax=axes[1, 2], marker="o", title="classifier_free, median nearest identity")
fig.tight_layout()
fig.savefig("images/results.png")
