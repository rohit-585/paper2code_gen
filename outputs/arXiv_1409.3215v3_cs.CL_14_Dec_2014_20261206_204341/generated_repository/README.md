# Sequence to Sequence Learning with Neural Networks

This repository provides a complete, clean PyTorch implementation of the sequence-to-sequence learning architecture described in the foundational paper: **"Sequence to Sequence Learning with Neural Networks"** (Sutskever et al., 2014).

## Overview
The model maps variable-length input sequences to variable-length output sequences using a multi-layered Long Short-Term Memory (LSTM) encoder-decoder architecture. Key features of the paper implemented here include:
- **Deep LSTM Encoder & Decoder**: 4-layer LSTMs with 1000 hidden units per layer and 1000-dimensional word embeddings.
- **Reversed Source Sentences**: Reversing the order of words in source sentences while keeping target sentences unchanged to introduce short-term dependencies and simplify optimization.
- **Beam Search Decoding**: Left-to-right beam search decoder with beam size $B$.
- **SMT Rescoring**: Combining LSTM log-probabilities with SMT 1000-best lists.
- **Training Regime**: SGD optimizer with fixed learning rate 0.7, halving every half epoch after 5 epochs up to 7.5 epochs, with gradient norm clipping at threshold 5.

## Repository Structure
- `config.py`: Hyperparameters and configuration settings.
- `model.py`: Encoder, Decoder, and Seq2Seq deep LSTM architecture.
- `train.py`: Training loop with length-based batching, uniform weight initialization, and gradient clipping.
- `evaluate.py`: Evaluation utilities and BLEU score computation.
- `decoding.py`: Left-to-right beam search decoder.
- `rescoring.py`: 1000-best SMT hypothesis rescoring module.
- `requirements.txt`: Python package dependencies.
