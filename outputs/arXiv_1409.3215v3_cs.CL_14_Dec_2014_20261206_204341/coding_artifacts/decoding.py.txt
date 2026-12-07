"""
Left-to-right beam search decoder for extracting translations (Paper Section 3.2).
"""

import torch
import torch.nn.functional as F
from config import Config
from model import Seq2Seq

class BeamSearchDecoder:
    def __init__(self, model: Seq2Seq, config: Config):
        self.model = model
        self.config = config

    def decode(self, src_seq, beam_size=None):
        """
        Perform beam search decoding for a single source sentence.
        src_seq: [1, src_len] (reversed)
        """
        if beam_size is None:
            beam_size = self.config.beam_size

        self.model.eval()
        with torch.no_grad():
            h, c = self.model.encoder(src_seq)
            
            # Initial hypothesis: start with <BOS> token (assumed index 1 or similar)
            bos_idx = 1
            eos_idx = 2
            
            # Hypothesis structure: (score, sequence, hidden_state, cell_state)
            beam = [(0.0, [bos_idx], h, c)]
            completed_hypotheses = []

            for step in range(self.config.max_decode_len):
                new_beam = []
                for score, seq, h_t, c_t in beam:
                    if seq[-1] == eos_idx:
                        completed_hypotheses.append((score, seq))
                        continue

                    last_token = torch.tensor([[seq[-1]]], dtype=torch.long, device=src_seq.device)
                    logits, h_next, c_next = self.model.decoder(last_token, h_t, c_t)
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)

                    topk_log_probs, topk_indices = torch.topk(log_probs, beam_size, dim=-1)

                    for i in range(beam_size):
                        token = topk_indices[0, i].item()
                        token_score = topk_log_probs[0, i].item()
                        new_score = score + token_score
                        new_seq = seq + [token]
                        new_beam.append((new_score, new_seq, h_next, c_next))

                # Sort and select top B hypotheses
                new_beam = sorted(new_beam, key=lambda x: x[0], reverse=True)
                beam = new_beam[:beam_size]

                if len(completed_hypotheses) >= beam_size:
                    break

            # Add remaining beam items to completed
            for score, seq, _, _ in beam:
                completed_hypotheses.append((score, seq))

            # Return best hypothesis
            best_hypothesis = max(completed_hypotheses, key=lambda x: x[0])
            return best_hypothesis[1]
