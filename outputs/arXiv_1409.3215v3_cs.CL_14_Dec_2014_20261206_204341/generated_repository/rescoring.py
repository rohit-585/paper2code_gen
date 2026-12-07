"""
SMT n-best list rescoring module (Paper Section 3.2).
"""

import torch
import torch.nn.functional as F
from config import Config
from model import Seq2Seq

class SMTRescorer:
    def __init__(self, model: Seq2Seq, config: Config):
        self.model = model
        self.config = config

    def rescore_hypothesis(self, src_seq, hyp_tokens):
        """
        Compute the log probability of a hypothesis translation given the source sentence.
        src_seq: [1, src_len]
        hyp_tokens: list of token IDs representing the SMT hypothesis
        """
        self.model.eval()
        with torch.no_grad():
            h, c = self.model.encoder(src_seq)
            
            # Prepare input sequence (prepend BOS, append EOS)
            bos_idx = 1
            eos_idx = 2
            seq_input = [bos_idx] + hyp_tokens + [eos_idx]
            
            tgt_tensor = torch.tensor([seq_input], dtype=torch.long, device=src_seq.device)
            tgt_in = tgt_tensor[:, :-1]
            tgt_out = tgt_tensor[:, 1:]

            logits, _, _ = self.model.decoder(tgt_in, h, c)
            log_probs = F.log_softmax(logits, dim=-1)

            # Sum log probabilities of the target sequence
            total_log_prob = 0.0
            for t in range(tgt_out.size(1)):
                token_id = tgt_out[0, t].item()
                if token_id != 0:
                    total_log_prob += log_probs[0, t, token_id].item()

            return total_log_prob

    def rescore_nbest_list(self, src_seq, nbest_list, smt_scores, alpha=0.5):
        """
        Rescore 1000-best lists by taking an even average of SMT score and LSTM score (Paper Section 3.2).
        nbest_list: list of list of token IDs
        smt_scores: list of float SMT scores
        """
        rescored_results = []
        for hyp, smt_score in zip(nbest_list, smt_scores):
            lstm_score = self.rescore_hypothesis(src_seq, hyp)
            combined_score = alpha * smt_score + (1.0 - alpha) * lstm_score
            rescored_results.append((combined_score, hyp))

        # Sort by combined score descending
        rescored_results = sorted(rescored_results, key=lambda x: x[0], reverse=True)
        return rescored_results[0][1]
