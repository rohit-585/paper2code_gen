import math
from typing import List, Tuple
import torch
import torch.nn.functional as F

from config import TransformerConfig, get_base_config
from model import Transformer


def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    max_len: int,
    bos_idx: int,
    eos_idx: int,
    pad_idx: int,
) -> torch.Tensor:
    """
    Greedy auto-regressive decoding.
    """
    model.eval()
    device = src.device
    batch_size = src.size(0)

    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)

    ys = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len):
        tgt_mask = model.make_tgt_mask(ys)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        logits = model.generator(out[:, -1:, :])
        next_token = torch.argmax(logits, dim=-1)

        ys = torch.cat([ys, next_token], dim=1)
        finished = finished | (next_token.squeeze(1) == eos_idx)
        if finished.all():
            break

    return ys


def beam_search_decode(
    model: Transformer,
    src: torch.Tensor,
    beam_size: int = 4,
    alpha: float = 0.6,
    max_len: int = 60,
    bos_idx: int = 1,
    eos_idx: int = 2,
) -> List[int]:
    """
    Beam search decoding with length penalty (Section 6.1):
    LP(Y) = ((5 + |Y|) / (5 + 1))^alpha (Wu et al. 2016)
    Processes a single sequence: src [1, seq_len]
    """
    model.eval()
    device = src.device
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)

    # Each candidate is: (log_prob, [token_ids])
    candidates: List[Tuple[float, List[int]]] = [(0.0, [bos_idx])]
    completed: List[Tuple[float, List[int]]] = []

    for _ in range(max_len):
        new_candidates = []
        for score, seq in candidates:
            if seq[-1] == eos_idx:
                completed.append((score, seq))
                continue

            ys = torch.tensor([seq], dtype=torch.long, device=device)
            tgt_mask = model.make_tgt_mask(ys)
            out = model.decode(ys, memory, src_mask, tgt_mask)
            logits = model.generator(out[:, -1, :])
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)
            for k in range(beam_size):
                next_tok = topk_indices[k].item()
                cand_score = score + topk_log_probs[k].item()
                new_candidates.append((cand_score, seq + [next_tok]))

        # Rank candidates by length-penalized score
        def lp_score(cand: Tuple[float, List[int]]) -> float:
            s, q = cand
            length = len(q)
            penalty = ((5.0 + length) / 6.0) ** alpha
            return s / penalty

        new_candidates.sort(key=lp_score, reverse=True)
        candidates = new_candidates[:beam_size]

        if len(completed) >= beam_size:
            break

    all_candidates = completed + candidates
    all_candidates.sort(key=lambda x: x[0] / (((5.0 + len(x[1])) / 6.0) ** alpha), reverse=True)
    return all_candidates[0][1]


def compute_bleu(reference: List[int], hypothesis: List[int], max_n: int = 4) -> float:
    """
    Calculate sentence-level BLEU score with standard brevity penalty.
    """
    ref_len = len(reference)
    hyp_len = len(hypothesis)
    if hyp_len == 0:
        return 0.0

    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)

    precisions = []
    for n in range(1, max_n + 1):
        hyp_ngrams = {}
        for i in range(len(hypothesis) - n + 1):
            ngram = tuple(hypothesis[i:i + n])
            hyp_ngrams[ngram] = hyp_ngrams.get(ngram, 0) + 1

        ref_ngrams = {}
        for i in range(len(reference) - n + 1):
            ngram = tuple(reference[i:i + n])
            ref_ngrams[ngram] = ref_ngrams.get(ngram, 0) + 1

        clipped_matches = sum(min(count, ref_ngrams.get(ng, 0)) for ng, count in hyp_ngrams.items())
        total_hyp = max(len(hypothesis) - n + 1, 0)
        if total_hyp == 0 or clipped_matches == 0:
            precisions.append(1e-10)
        else:
            precisions.append(clipped_matches / total_hyp)

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    return bp * geo_mean * 100.0


def evaluate_toy_example():
    """
    Demonstrates end-to-end inference and evaluation using beam search.
    """
    config = get_base_config()
    config.src_vocab_size = 50
    config.tgt_vocab_size = 50

    model = Transformer(config)
    model.eval()

    # Dummy source sequence
    src = torch.tensor([[10, 20, 30, 40, 5, 15, 25]], dtype=torch.long)
    max_len = src.size(1) + config.max_len_offset

    print(f"Source sequence: {src.squeeze(0).tolist()}")

    greedy_out = greedy_decode(
        model, src, max_len=max_len, bos_idx=config.bos_idx, eos_idx=config.eos_idx, pad_idx=config.pad_idx
    )
    print(f"Greedy output sequence: {greedy_out.squeeze(0).tolist()}")

    beam_out = beam_search_decode(
        model,
        src,
        beam_size=config.beam_size,
        alpha=config.length_penalty_alpha,
        max_len=max_len,
        bos_idx=config.bos_idx,
        eos_idx=config.eos_idx,
    )
    print(f"Beam search output sequence: {beam_out}")

    # Reference (toy reversal)
    ref = list(reversed(src.squeeze(0).tolist()))
    bleu = compute_bleu(ref, beam_out[1:-1])  # Exclude BOS/EOS
    print(f"Toy BLEU vs reversal reference: {bleu:.2f}")


if __name__ == "__main__":
    evaluate_toy_example()
