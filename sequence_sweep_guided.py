import pandas as pd

import classifier_guided_generator as generator
from src.protgen.data import FAMILIES

output_csv = "results/sequences/classifier_guided_lambda_sweep.csv"
N = 100
MAX_LENGTH = 129
VERBOSE = False

# Create combinations of families and lambda values and iterate
SETTINGS = [(family, lambda_) for family in FAMILIES for lambda_ in [0, 0.25, 0.5, 1, 2, 4, 8]]

rows = []
for family, lambda_ in SETTINGS:
    
    setting = f"cg_{family}_lam{lambda_:g}"
    
    for i in range(N):
        print(f"{setting}: {i + 1} of {N}") if VERBOSE else None
        
        sequence = generator.LSTM_generator(
            generator.model, 
            FAMILIES.index(family), # index of the family name
            lambda_,
            MAX_LENGTH
        )
        
        rows.append({"sequence": sequence, "setting": setting, "method": "cg",
                     "target_family": family, "strength": float(lambda_)})

pd.DataFrame(rows).to_csv(output_csv, index=False)
print(f"wrote {output_csv}: {len(rows)} sequences, {len(SETTINGS)} settings")
