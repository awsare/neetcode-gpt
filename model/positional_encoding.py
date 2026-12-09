import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_positional_encoding(self, seq_len: int, d_model: int) -> NDArray[np.float64]:
        # PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        # PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
        #
        # Hint: Use np.arange() to create position and dimension index vectors,
        # then compute all values at once with broadcasting (no loops needed).
        # Assign sine to even columns (PE[:, 0::2]) and cosine to odd columns (PE[:, 1::2]).
        # Round to 5 decimal places.
        
        # empty positional encoding matrix
        PE = np.zeros((seq_len, d_model))

        # position index
        position = np.arange(seq_len).reshape(-1, 1)

        # common division term
        div_term = 10000 ** (np.arange(0, d_model, 2) / d_model)

        # even indices, for all rows, start at zero and step by two
        PE[:, 0::2] = np.sin(position / div_term)
        # odd indices, for all rows, start at one and step by two
        PE[:, 1::2] = np.cos(position / div_term[:PE[:, 1::2].shape[1]])

        return np.round(PE, 5)
