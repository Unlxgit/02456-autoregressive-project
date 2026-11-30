import pandas as pd
import torch
import torch.nn.functional as F

import classifier_free_guided_generator as generator
from config import *
from src.protgen.utils.utils import decode_dict

output_csv = "results/sequences/classifier_free_w_sweep.csv"
N = 100
MAX_LENGTH = 129
SEED = 0
VERBOSE = False
PAD, BOS, EOS = 0, 1, 2

# Create combinations of families and lambda values and iterate
SETTINGS = [(family, w) for family in FAMILIES for w in [-1, -0.75, -0.5, 0, 1, 3, 7]]

model = generator.model.to(DEVICE)
torch.manual_seed(SEED)

rows = []
for family, w in SETTINGS:

    setting = f"cfg_{family}_w{w:g}"
    print(f"{setting}: {N} sequences") if VERBOSE else None

    tokens = torch.full((N, 1), BOS, dtype=torch.long, device=DEVICE)
    families = torch.full((N,), FAMILIES.index(family), dtype=torch.int32, device=DEVICE)

    for _ in range(MAX_LENGTH):
        scores = model.evaluate(tokens, families, w)[:, -1, :] # only the last token
        scores[:, [PAD, BOS]] = float("-inf")

        probabilities = F.softmax(scores, dim=-1)
        next_tokens = torch.multinomial(probabilities, 1) 
        tokens = torch.cat([tokens, next_tokens], dim=1) # append to sequence

        if (tokens == EOS).any(dim=1).all(): # end at first EOS  
            break

    for row in tokens[:, 1:].tolist():
        end = row.index(EOS) if EOS in row else len(row)
        rows.append({"sequence": "".join(decode_dict[token] for token in row[:end]),
                     "setting": setting, "method": "cfg",
                     "target_family": family, "strength": float(w)})

pd.DataFrame(rows).to_csv(output_csv, index=False)
print(f"wrote {output_csv}: {len(rows)} sequences, {len(SETTINGS)} settings")
