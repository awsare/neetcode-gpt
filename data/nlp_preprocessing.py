import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        merged = positive + negative

        # one long string
        all_words = " ".join(merged)
        # unique set of words
        vocabulary = sorted(set(all_words.split()))

        # id dictionary, +1 because 0 is saved for padding
        ids = {word: i+1 for i, word in enumerate(vocabulary)}

        # each word becomes its token
        tokenized = [
            torch.tensor(
            [ids[word] for word in sentence.split()]
            ) 
            for sentence in merged]

        # add padding to tensors
        padded = nn.utils.rnn.pad_sequence(tokenized, batch_first=True)

        return padded
        
