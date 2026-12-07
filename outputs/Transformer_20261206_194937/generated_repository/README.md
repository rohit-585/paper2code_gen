# Attention Is All You Need (Vaswani et al., 2017)

This repository provides a clean, modular, and self-contained PyTorch implementation of the **Transformer** model described in *"Attention Is All You Need"* (Vaswani et al., NIPS 2017).

## Paper Summary

- **Core Concept**: Eliminates recurrence and convolutions entirely, relying solely on multi-head self-attention and cross-attention mechanisms.
- **Encoder & Decoder Stacks**: Stack of $N = 6$ identical layers for base and big models (and $N = 4$ for English constituency parsing).
- **Scaled Dot-Product Attention**:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- **Multi-Head Attention**:
  $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$
  where $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$
- **Position-wise Feed-Forward Networks**:
  $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
- **Sinusoidal Positional Encoding**:
  $$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{\text{model}}})$$
  $$PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})$$
- **Weight Tying & Scaling**: Input and output embedding weights are shared with the pre-softmax linear transformation; embeddings are scaled by $\sqrt{d_{\text{model}}}$.
- **Optimizer & Schedule**: Adam optimizer ($\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$) with warmup learning rate schedule:
  $$\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min(\text{step}^{-0.5}, \text{step} \cdot \text{warmup\_steps}^{-1.5})$$
- **Regularization**: Residual dropout ($P_{\text{drop}} = 0.1$) and label smoothing ($\epsilon_{\text{ls}} = 0.1$).
- **Inference**: Beam search with beam size 4, length penalty $\alpha = 0.6$, and checkpoint averaging.

## File Structure

- `config.py`: Architecture configs for Base ($d_{\text{model}}=512, h=8, d_{ff}=2048$), Big ($d_{\text{model}}=1024, h=16, d_{ff}=4096$), and Parsing variants.
- `model.py`: Full implementation of Scaled Dot-Product Attention, Multi-Head Attention, Positional Encoding, Encoder/Decoder stacks, masking, and the top-level Transformer.
- `train.py`: Training pipeline featuring the custom inverse square-root warmup scheduler, label smoothing loss, and checkpoint averaging.
- `evaluate.py`: Beam search decoder with length penalty, greedy decoder, and BLEU evaluation.
- `requirements.txt`: Python package requirements.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Run Training Verification
```bash
python train.py
```

### Run Evaluation and Beam Search
```bash
python evaluate.py
```
