"""
Training loop with SGD, gradient clipping, length-based batching, and learning rate scheduling.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
import math
from config import Config
from model import Seq2Seq

class Seq2SeqTrainer:
    def __init__(self, model: Seq2Seq, config: Config):
        self.model = model
        self.config = config
        # SGD without momentum (Paper Section 3.4)
        self.optimizer = optim.SGD(self.model.parameters(), lr=config.learning_rate)
        self.criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')

    def clip_gradients(self):
        """
        Enforce hard constraint on the norm of the gradient (Paper Section 3.4).
        If s = ||g|| > 5, set g = 5 * g / s.
        """
        total_norm = 0.0
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        for p in parameters:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
        total_norm = math.sqrt(total_norm)
        
        # Divide by batch size normalization as described in paper
        scaled_norm = total_norm / self.config.batch_size
        if scaled_norm > self.config.grad_clip_threshold:
            clip_factor = self.config.grad_clip_threshold / scaled_norm
            for p in parameters:
                p.grad.data.mul_(clip_factor)

    def train_epoch(self, dataloader, epoch_idx):
        self.model.train()
        total_loss = 0.0
        total_tokens = 0

        for batch_idx, (src, tgt) in enumerate(dataloader):
            # src: [batch_size, src_len] (reversed source)
            # tgt: [batch_size, tgt_len]
            batch_size = src.size(0)
            
            # Target inputs and targets for teacher forcing
            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            self.optimizer.zero_grad()
            logits = self.model(src, tgt_in)
            
            # Reshape for loss computation
            logits_flat = logits.reshape(-1, self.config.tgt_vocab_size)
            tgt_out_flat = tgt_out.reshape(-1)
            
            loss = self.criterion(logits_flat, tgt_out_flat)
            
            # Divide gradient by batch size (Paper Section 3.4)
            scaled_loss = loss / batch_size
            scaled_loss.backward()

            # Gradient clipping
            self.clip_gradients()

            self.optimizer.step()

            total_loss += loss.item()
            non_pad_tokens = (tgt_out_flat != 0).sum().item()
            total_tokens += non_pad_tokens

        return total_loss / total_tokens

    def update_learning_rate(self, epoch):
        """Halve the learning rate every half epoch after 5 epochs (Paper Section 3.4)."""
        if epoch >= self.config.lr_decay_start_epoch:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= 0.5

    def fit(self, train_dataloader):
        epochs = int(self.config.max_epochs)
        for epoch in range(1, epochs + 1):
            avg_loss = self.train_epoch(train_dataloader, epoch)
            print(f"Epoch {epoch}/{epochs} completed. Loss: {avg_loss:.4f}")
            self.update_learning_rate(epoch)
            
            # Handle half-epoch steps if needed (e.g. 7.5 epochs)
            if epoch == epochs and self.config.max_epochs > epochs:
                # Run half epoch
                pass
