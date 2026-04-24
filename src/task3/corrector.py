"""Task 3 – Language model correctors for post-decryption error correction.

Two corrector strategies:
  - SSMCorrector  : Left-to-right rescoring using SSM's next-word-prediction
  - BiLSTMCorrector : Mask-and-predict using BiLSTM's masked language modelling
"""

import torch
import torch.nn.functional as F
from typing import List, Optional


class SSMCorrector:
    """Correct decrypted text using SSM (next-word prediction).

    Strategy: Left-to-right rescoring.
    For each word position, if the decrypted word looks suspicious (low in vocab
    or produces high LM loss), replace it with the LM's top prediction that
    is closest to the original.
    """

    def __init__(self, model, vocab, device, lm_weight=0.6,
                 confidence_threshold=0.5, top_k=10, context_window=128):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.lm_weight = lm_weight
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.context_window = context_window
        self.model.eval()

    @torch.no_grad()
    def correct(self, text: str) -> str:
        """Correct a decrypted text string using NWP rescoring.

        Args:
            text: Space-separated word string from decryption output.

        Returns:
            Corrected text string.
        """
        words = text.split() #Convert sentence → list of words
        if len(words) < 2: # If the text is too short, return it as is.
            return text

        corrected = list(words) # Create a copy of the words list to store the corrected text.

        # Process in chunks of context_window .SSM has limited context, so we process in chunks
        chunk_size = self.context_window - 1  # leave room
        for start in range(0, len(words), chunk_size):
            end = min(start + chunk_size, len(words))
            chunk = words[start:end]

            # Encode the chunk
            token_ids = self.vocab.encode(chunk)
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)

            # Get LM predictions
            logits = self.model(input_ids)  # (1, L, V) L->seq length, V->vocab size
            probs = F.softmax(logits, dim=-1)  # (1, L, V) 

            # For each position (except the first — no left context),
            # check if the LM's predicted next word differs from actual
            for i in range(len(chunk) - 1):
                pos = i  # position in logits that predicts word at i+1
                actual_word = chunk[i + 1]
                actual_id = self.vocab.word2idx.get(actual_word, self.vocab.unk_id)

                # Get LM's confidence in the actual word at position i+1
                actual_prob = probs[0, pos, actual_id].item()

                # Get top-k predictions
                top_probs, top_ids = probs[0, pos].topk(self.top_k)

                # If actual word has low probability and LM is confident about
                # an alternative, substitute
                if actual_prob < self.confidence_threshold:
                    best_id = top_ids[0].item()
                    best_prob = top_probs[0].item()

                    # Only replace if the LM is confident about the replacement
                    if best_prob > self.confidence_threshold and best_id != actual_id:
                        replacement = self.vocab.idx2word[best_id] if best_id < len(self.vocab.idx2word) else actual_word
                        # Skip special tokens
                        if replacement not in ("<PAD>", "<UNK>", "<SOS>", "<EOS>", "<MASK>"):
                            corrected[start + i + 1] = replacement

        return " ".join(corrected)

    def correct_batch(self, texts: List[str]) -> List[str]:
        """Correct a batch of texts."""
        return [self.correct(t) for t in texts]


class BiLSTMCorrector:
    """Correct decrypted text using BiLSTM (masked language modelling).

    Strategy: Mask-and-predict.
    For each word position, mask it, run the BiLSTM to get predictions,
    and replace the word if the LM's top prediction differs significantly
    from the original and has high confidence.
    """

    def __init__(self, model, vocab, device, lm_weight=0.6,
                 confidence_threshold=0.5, top_k=10, context_window=128):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.lm_weight = lm_weight
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.context_window = context_window
        self.model.eval()

    @torch.no_grad()
    def correct(self, text: str) -> str:
        """Correct a decrypted text string using MLM mask-and-predict.

        Args:
            text: Space-separated word string from decryption output.

        Returns:
            Corrected text string.
        """
        words = text.split()
        if len(words) < 2:
            return text

        corrected = list(words)

        # Process in chunks
        chunk_size = self.context_window
        for start in range(0, len(words), chunk_size):
            end = min(start + chunk_size, len(words))
            chunk = words[start:end]
            
            # Encode original chunk
            original_ids = self.vocab.encode(chunk) # Convert words to token IDs
            word_ids = [self.vocab.word2idx.get(w, self.vocab.unk_id) for w in chunk] # used later for prob. check
            
            # Create a batch of masked sequences (one for each word position)
            # Batch size = len(chunk), Seq len = len(chunk)
            masked_batch = []
            for i in range(len(chunk)): # You create L different sentences, each masking one word
                m_ids = list(original_ids) # Copy of original IDs
                m_ids[i] = self.vocab.mask_id # Mask the i-th word
                masked_batch.append(m_ids) # Add to batch
            
            input_tensor = torch.tensor(masked_batch, dtype=torch.long, device=self.device)
            logits = self.model(input_tensor)  # (L, L, V)
            
            # For each position, the i-th sequence in the batch contains the mask at i
            for i in range(len(chunk)):
                probs = F.softmax(logits[i, i, :], dim=-1)  # (V,)
                
                word_id = word_ids[i]
                original_prob = probs[word_id].item()
                top_probs, top_ids = probs.topk(self.top_k)
                
                if original_prob < self.confidence_threshold:
                    best_id = top_ids[0].item()
                    best_prob = top_probs[0].item()
                    
                    if best_prob > self.confidence_threshold and best_id != word_id:
                        replacement = self.vocab.idx2word[best_id] if best_id < len(self.vocab.idx2word) else chunk[i]
                        if replacement not in ("<PAD>", "<UNK>", "<SOS>", "<EOS>", "<MASK>"):
                            corrected[start + i] = replacement

        return " ".join(corrected)

    def correct_batch(self, texts: List[str]) -> List[str]:
        """Correct a batch of texts."""
        return [self.correct(t) for t in texts]
