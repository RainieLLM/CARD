#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
card.py - CARD: Cluster-level Adaptation with Reward-guided Decoding
论文完全对齐版本
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class CardLogitSteerConfig:
    """CARD配置"""
    hidden_size: int
    projection_dim: int
    vocab_size: int
    num_users: int
    fix_user_embeddings: bool = False
    freeze_base_model: bool = True

class CardLogitSteerModel(nn.Module):
    """
    CARD logits steering model.
    
    对齐论文：
    - 提取last-4层hidden states
    - 对所有位置计算steering
    - 只在answer位置应用correction
    """
    
    def __init__(self, base_model: nn.Module, config: CardLogitSteerConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config
        
        if config.freeze_base_model:
            for p in self.base_model.parameters():
                p.requires_grad = False
        
        # 自动检测dtype
        base_dtype = next(base_model.parameters()).dtype
        
        # P: (4H -> J)
        self.proj = nn.Linear(
            4 * config.hidden_size,
            config.projection_dim,
            bias=False
        ).to(dtype=base_dtype)
        
        # U: (J -> |V|)
        self.vocab_map = nn.Linear(
            config.projection_dim,
            config.vocab_size,
            bias=False
        ).to(dtype=base_dtype)
        
        # λ_u: user embeddings
        self.user_embeddings = nn.Embedding(
            config.num_users,
            config.projection_dim
        ).to(dtype=base_dtype)
        
        if config.fix_user_embeddings:
            for p in self.user_embeddings.parameters():
                p.requires_grad = False
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        user_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        beta: float = 1.0,
        top_k: Optional[int] = None,
        return_correction: bool = False,
        **base_model_kwargs,
    ):
        """
        Forward pass with per-position steering.
        
        Args:
            input_ids: (B, T)
            attention_mask: (B, T)
            user_ids: (B,) user indices
            labels: (B, T) with -100 for non-answer tokens
            beta: personalization strength
            top_k: apply correction only on top-k tokens
            return_correction: return delta logits
        
        Returns:
            logits: (B, T, V) corrected logits
            delta: (B, T, V) correction (optional)
        """
        # 1. Base model forward
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **base_model_kwargs,
        )
        
        base_logits = outputs.logits          # (B, T, V)
        hidden_states = outputs.hidden_states # tuple of (B, T, H)
        
        if user_ids is None:
            return base_logits, None
        
        if user_ids.dim() > 1:
            user_ids = user_ids.view(-1)
        
        batch_size, seq_len, vocab_size = base_logits.shape
        
        # 2. Extract last-4-layer hidden states for ALL positions
        last4_layers = hidden_states[-4:]  # 4 layers, each (B, T, H)
        concat_all = torch.cat(last4_layers, dim=-1)  # (B, T, 4H)
        
        # 3. Shared representation for all positions
        z = self.proj(concat_all)  # (B, T, J)
        
        # 4. User preference vectors
        user_vecs = self.user_embeddings(user_ids)  # (B, J)
        user_vecs = user_vecs.unsqueeze(1)  # (B, 1, J) - broadcast
        
        # 5. Element-wise modulation
        s = z * user_vecs  # (B, T, J)
        
        # 6. Logits correction
        delta = self.vocab_map(s)  # (B, T, V)
        
        # 7. Mask to answer positions only (for training)
        if labels is not None:
            answer_mask = (labels != -100).unsqueeze(-1).float()  # (B, T, 1)
            delta = delta * answer_mask
        
        # 8. Top-k restriction per position
        if top_k is not None and top_k < vocab_size:
            k = max(1, min(top_k, vocab_size))
            _, topk_indices = torch.topk(base_logits, k=k, dim=-1)  # (B, T, k)
            
            # Create mask: (B, T, V)
            mask = torch.zeros_like(base_logits, dtype=torch.bool)
            mask.scatter_(2, topk_indices, True)
            
            delta = torch.where(mask, delta, torch.zeros_like(delta))
        
        # 9. Apply scaling and correction
        corrected_logits = base_logits + beta * delta  # (B, T, V)
        
        return (corrected_logits, delta) if return_correction else (corrected_logits, None)

def _sequence_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    计算序列log概率：log p(y|x,u) = Σ_t log p(y_t|x,y_<t,u)
    """
    B, T, V = logits.shape
    
    logits_flat = logits.view(B * T, V)
    labels_flat = labels.view(B * T)
    
    ce = F.cross_entropy(
        logits_flat,
        labels_flat,
        reduction="none",
        ignore_index=ignore_index,
    )
    
    ce = ce.view(B, T)
    mask = (labels != ignore_index).float()
    token_logprobs = -ce * mask
    seq_logprobs = token_logprobs.sum(dim=1)
    
    return seq_logprobs

def pairwise_preference_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    pos_labels: torch.Tensor,
    neg_labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Bradley-Terry pairwise preference loss
    
    Normalized by sequence length for:
    - Numerical stability
    - Length-invariant comparison
    - Standard practice in preference learning
    """
    # 1. 计算序列log概率（求和）
    pos_logprob_sum = _sequence_logprobs(pos_logits, pos_labels, ignore_index)  # (B,)
    neg_logprob_sum = _sequence_logprobs(neg_logits, neg_labels, ignore_index)  # (B,)
    
    # 2. 计算序列长度（有效tokens数）
    pos_len = (pos_labels != ignore_index).sum(dim=1).float().clamp(min=1)  # (B,)
    neg_len = (neg_labels != ignore_index).sum(dim=1).float().clamp(min=1)  # (B,)
    
    # 3. 归一化：平均每个token的log概率
    pos_logprob = pos_logprob_sum / pos_len  # (B,)
    neg_logprob = neg_logprob_sum / neg_len  # (B,)
    
    # 4. Bradley-Terry loss
    diff = pos_logprob - neg_logprob  # (B,)
    loss = -F.logsigmoid(diff).mean()
    
    return loss

def train_one_epoch(
    model: CardLogitSteerModel,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    tokenizer,  # ← 直接传入tokenizer（最安全）
    beta: float = 1.0,
    top_k: Optional[int] = 100,
    ignore_index: int = -100,
) -> float:
    """
    训练一个epoch
    
    Args:
        model: CardLogitSteerModel
        data_loader: yields (pos_input_ids, pos_labels, pos_user_ids,
                            neg_input_ids, neg_labels, neg_user_ids)
        optimizer: optimizer
        device: torch.device
        tokenizer: tokenizer object (用于获取pad_token_id)
        beta: personalization strength
        top_k: top-k for steering
        ignore_index: padding index
    
    Returns:
        avg_loss over the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # ✅ 从tokenizer获取pad_token_id（最可靠）
    pad_token_id = tokenizer.pad_token_id
    
    if pad_token_id is None:
        raise ValueError(
            "tokenizer.pad_token_id is None! "
            "请在训练脚本中设置: tokenizer.pad_token = tokenizer.eos_token"
        )
    
    for batch in data_loader:
        (
            pos_input_ids,
            pos_labels,
            pos_user_ids,
            neg_input_ids,
            neg_labels,
            neg_user_ids,
        ) = batch
        
        pos_input_ids = pos_input_ids.to(device)
        pos_labels = pos_labels.to(device)
        pos_user_ids = pos_user_ids.to(device)
        neg_input_ids = neg_input_ids.to(device)
        neg_labels = neg_labels.to(device)
        neg_user_ids = neg_user_ids.to(device)
        
        # 构造attention_mask
        pos_attention_mask = (pos_input_ids != pad_token_id).long()
        neg_attention_mask = (neg_input_ids != pad_token_id).long()
        
        optimizer.zero_grad()
        
        # Forward
        pos_logits, _ = model(
            input_ids=pos_input_ids,
            attention_mask=pos_attention_mask,
            user_ids=pos_user_ids,
            labels=pos_labels,
            beta=beta,
            top_k=top_k,
        )
        
        neg_logits, _ = model(
            input_ids=neg_input_ids,
            attention_mask=neg_attention_mask,
            user_ids=neg_user_ids,
            labels=neg_labels,
            beta=beta,
            top_k=top_k,
        )
        
        # Compute loss
        loss = pairwise_preference_loss(
            pos_logits,
            neg_logits,
            pos_labels,
            neg_labels,
            ignore_index=ignore_index,
        )
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += float(loss.item())
        num_batches += 1
    
    return total_loss / max(1, num_batches)