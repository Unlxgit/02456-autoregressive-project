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

    





