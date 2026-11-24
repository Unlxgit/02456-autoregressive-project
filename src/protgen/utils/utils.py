import torch
import torch.nn as nns
import numpy as np


def windowed_batch(batch, sequence_length=3, padding_value=0):

    left_padding = torch.full((batch.size(0), sequence_length-1),
                            padding_value, dtype=batch.dtype, 
                            device=batch.device)
    batch_with_padding = torch.cat([left_padding, batch], dim=1)

    return batch_with_padding.unfold(1, sequence_length, 1)


def load_frozen_model(frozen_model, weights):
    frozen_model.load_state_dict(weights)
    frozen_model.requires_grad_(False)
    frozen_model.eval()

    return frozen_model


decode_dict =   {   0: "<PAD>", 1: "<BOS>", 2: "<EOS>", 3: "A", 4: "C", 5: "D", 6: "E",
                    7: "F", 8: "G", 9: "H", 10: "I", 11: "K", 12: "L", 13: "M", 14: "N", 
                    15: "P", 16: "Q", 17: "R", 18: "S", 19: "T", 20: "V", 21: "W", 22: "Y"
                }

def generator_function(model, dims=32):
    generated_sequence = torch.full((dims, 129), 0) # TMP , dtype=int32
    generated_sequence[:, 0] = 1 

    for i in range(128):
        pred = model(generated_sequence)
        generated_sequences[:, i + 1] = pred[:, i] # insert probablilistic sampling
    
    # clean up for eos token
    generated_sequence = np.array(generated_sequence)
    itemindex = np.where(generated_sequence == 2)

    sequenc

    





