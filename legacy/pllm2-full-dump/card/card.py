"""
card_logitsteer.py
===================

This module implements a simplified version of the Card‑LogitSteer model
with a trainable projection matrix ``P``.  The implementation uses
PyTorch and Hugging Face's ``transformers`` library.  The core idea
behind Card‑LogitSteer is to personalize a frozen large language model
(LLM) by learning a low‑dimensional projection of the hidden states
from the last four layers of the model, a per‑user preference vector,
and a low‑rank mapping from this space to vocabulary logits.  During
training only these new parameters are optimized; the base model
remains unchanged.  At inference time the learned parameters are
applied to the hidden states of the LLM to adjust the token logits on
the fly and steer generation towards user‑specific preferences.

The code below defines:

``CardLogitSteerModel``
    A PyTorch ``nn.Module`` wrapping a frozen base model.  It learns
    three parameter groups: a projection ``P`` that maps the
    concatenated last‑four hidden states to a low‑dimensional space,
    a mapping ``U`` that projects this low‑dimensional representation
    into vocabulary space, and an embedding table ``user_embeddings``
    that stores a vector per user.  The forward method computes the
    additive logit correction for a batch of input sequences.

``pairwise_loss``
    An implementation of a pairwise logistic (Bradley–Terry / BPR)
    loss.  Given the base logits for positive and negative sequences
    and their respective corrections, it encourages higher likelihood
    on the positive example.

``train_one_epoch``
    A routine that trains ``P``, ``U`` and ``user_embeddings`` for one
    epoch using a provided data loader.  It assumes the data loader
    yields batches containing tensors for the last‑four hidden
    states, base logits, user ids and labels, and that negative
    examples are paired with positive examples in the batch.

This code is intended as a **template** rather than a turnkey
training script.  To integrate it into a project you will need to
construct a dataset that yields the required tensors (e.g. by
computing hidden states with a frozen model and pairing positive
examples with appropriate group‑level negatives).  For a full
explanation of the model and its training objectives, please refer
to the accompanying documentation in ``card_logitsteer_explanation.md``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple, Optional, List


@dataclass
class CardLogitSteerConfig:
    """Configuration for the Card‑LogitSteer model.

    Attributes
    ----------
    hidden_size: int
        The size of the hidden states in the base model.
    projection_dim: int
        The dimensionality of the low‑rank projection space.
    vocab_size: int
        The size of the vocabulary for the base model.
    num_users: int
        The number of unique users.  A separate preference vector is
        learned for each user.
    fix_user_embeddings: bool, optional
        If set to ``True``, user embeddings are not updated during
        training.  Default is ``False``.
    freeze_base_model: bool, optional
        If ``True``, the base model's parameters will be frozen.  By
        default this is ``True`` since Card‑LogitSteer is designed to
        personalize a frozen model.  However, you can set this to
        ``False`` to fine‑tune the base model jointly.
    """

    hidden_size: int
    projection_dim: int
    vocab_size: int
    num_users: int
    fix_user_embeddings: bool = False
    freeze_base_model: bool = True


class CardLogitSteerModel(nn.Module):
    """Card‑LogitSteer module implementing trainable P, U and user vectors.

    Parameters
    ----------
    base_model : nn.Module
        A language model returning hidden states when called with
        ``output_hidden_states=True``.  It should return a tuple of
        (loss, logits, hidden_states) or similar depending on the
        model type.
    config : CardLogitSteerConfig
        The configuration specifying dimensions and hyperparameters.

    Notes
    -----
    The module assumes that the base model returns a list of hidden
    states when ``output_hidden_states=True`` is passed in forward
    calls.  The last four hidden states are extracted and
    concatenated along the hidden dimension.  They are then projected
    via a learnable matrix ``P`` into a lower dimensional space.  A
    per‑user vector is multiplied elementwise with this projected
    representation, and the resulting vector is mapped into
    vocabulary space via matrix ``U`` to produce an additive logit
    correction.  This correction is added to the base model's logits
    during training and inference.
    """

    def __init__(self, base_model: nn.Module, config: CardLogitSteerConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config

        # Optionally freeze the base model parameters.
        if config.freeze_base_model:
            for param in self.base_model.parameters():
                param.requires_grad = False

        # Projection matrix P: maps concatenated last‑4 hidden states
        # (size 4*hidden_size) to a lower dimension (projection_dim).
        self.P = nn.Parameter(
            torch.randn(config.projection_dim, 4 * config.hidden_size) * 0.02
        )

        # Mapping matrix U: projects the low‑dimensional vector to vocabulary space.
        self.U = nn.Parameter(
            torch.randn(config.vocab_size, config.projection_dim) * 0.02
        )

        # Per‑user preference vectors.  Each user gets a vector of length
        # ``projection_dim``.  Use an embedding layer for efficiency.
        self.user_embeddings = nn.Embedding(
            config.num_users, config.projection_dim
        )

        # Optionally prevent user embeddings from being updated.
        if config.fix_user_embeddings:
            for param in self.user_embeddings.parameters():
                param.requires_grad = False

    def extract_last_four(self, hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Concatenate the last four layers' hidden states.

        Parameters
        ----------
        hidden_states : tuple of Tensors
            Sequence of hidden states of shape (batch, seq_len, hidden).
            ``hidden_states[-1]`` is the last layer.

        Returns
        -------
        torch.Tensor
            Concatenated hidden states from the last four layers.  The
            returned tensor has shape (batch, seq_len, 4*hidden_size).
        """
        # Some models (e.g. GPT‑2/3) may return hidden states for each
        # layer including the embedding layer; we assume the last
        # entries correspond to the highest layers.
        last_four = hidden_states[-4:]
        # Concatenate along the hidden dimension.
        # Each tensor shape: (batch, seq_len, hidden_size)
        cat = torch.cat(last_four, dim=-1)
        return cat

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        user_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_correction: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute logits and optionally additive correction.

        Parameters
        ----------
        input_ids : torch.Tensor
            Input token ids of shape (batch, seq_len).
        attention_mask : torch.Tensor, optional
            Attention mask for the input sequences.
        user_ids : torch.Tensor, optional
            Tensor of shape (batch,) containing user indices.  If
            provided, used to select the corresponding user vectors.
        labels : torch.Tensor, optional
            Target token ids for computing the base model loss (if
            supported).  Not used in computing the correction.
        return_correction : bool, optional
            If True, also return the additive logit correction.

        Returns
        -------
        Tuple[torch.Tensor, Optional[torch.Tensor]]
            Tuple containing the base model logits (with correction
            applied) and optionally the correction tensor itself.

        Notes
        -----
        The output logits will include the additive correction if
        ``user_ids`` is supplied.  Otherwise the logits are simply
        returned from the base model.
        """
        # Forward through the base model.  We request hidden states.
        # Different models return different tuples; we check for
        # presence of 'hidden_states'.
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            labels=labels,
        )
        # base_logits shape: (batch, seq_len, vocab_size)
        base_logits = outputs.logits
        hidden_states = outputs.hidden_states

        if user_ids is None:
            # No personalization; return base logits only.
            return base_logits, None

        # Extract last‑four hidden states and pool over sequence to
        # obtain a single vector per sample.  Depending on use case you
        # may average over tokens or take only the last token.  Here
        # we average to capture global context.
        last4 = self.extract_last_four(hidden_states)  # (batch, seq_len, 4*hidden_size)
        # Mean pool over sequence length dimension.
        last4_pooled = last4.mean(dim=1)  # (batch, 4*hidden_size)

        # Project to low‑dimensional space (batch, J)
        z = torch.matmul(last4_pooled, self.P.t())  # (batch, projection_dim)

        # Elementwise multiplication with user embeddings.
        # Get user vectors of shape (batch, projection_dim).
        user_vecs = self.user_embeddings(user_ids)
        s = z * user_vecs

        # Map to vocab space: (batch, vocab_size) using matrix
        # multiplication.  We apply the correction uniformly to
        # all time steps; this assumes that the pooled representation
        # captures the user's global style for the given context.  If
        # token‑level correction is desired, use the last hidden
        # state instead of pooling.
        delta = torch.matmul(s, self.U.t())  # (batch, vocab_size)

        # Add correction to the last token logits only.  This is a
        # common approach in sequence modeling where we care about
        # shifting the distribution over the next token.  If you want
        # to apply the correction to all tokens, broadcast delta
        # across seq_len dimension.
        # Expand delta to (batch, seq_len, vocab_size).
        seq_len = base_logits.size(1)
        delta_expanded = delta.unsqueeze(1).expand(-1, seq_len, -1)

        # Add and return.
        logits = base_logits + delta_expanded
        return (logits, delta_expanded) if return_correction else (logits, None)


def pairwise_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    labels: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """Compute pairwise logistic loss for personalized generation.

    Given the logits (after applying correction) for a positive
    sequence and a negative sequence, the objective encourages the
    model to assign higher likelihood to the positive sequence.

    Parameters
    ----------
    pos_logits : torch.Tensor
        Logits for positive sequences (batch, seq_len, vocab_size).
    neg_logits : torch.Tensor
        Logits for negative sequences (batch, seq_len, vocab_size).
    labels : torch.Tensor
        Target token indices for the positive sequences (batch, seq_len).
    beta : float, optional
        Scaling factor applied to the log likelihood difference.  A
        larger ``beta`` increases the margin between positive and
        negative samples.

    Returns
    -------
    torch.Tensor
        The scalar pairwise loss.
    """
    # Compute per‑token log likelihoods.  Use cross entropy to get
    # negative log likelihood, then sum over tokens.
    # For positive sequences.
    pos_loss = F.cross_entropy(
        pos_logits.view(-1, pos_logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view(labels.size())
    pos_logprob = -pos_loss.sum(dim=1)  # (batch,)

    # For negative sequences, we need the log likelihood under
    # pos_labels.  We use the negative log likelihood computed with
    # pos_labels but with negative logits.
    neg_loss = F.cross_entropy(
        neg_logits.view(-1, neg_logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view(labels.size())
    neg_logprob = -neg_loss.sum(dim=1)  # (batch,)

    # Bradley–Terry pairwise loss: log σ(β (pos - neg))
    # We want pos_logprob > neg_logprob.
    diff = beta * (pos_logprob - neg_logprob)
    loss = -F.logsigmoid(diff).mean()
    return loss


def train_one_epoch(
    model: CardLogitSteerModel,
    data_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float = 1.0,
) -> float:
    """Train the Card‑LogitSteer model for one epoch.

    Assumes that the data loader yields batches of the form:

    ``batch = (pos_input_ids, pos_labels, pos_user_ids,
               neg_input_ids, neg_labels, neg_user_ids)``

    Each tensor has shape (batch_size, seq_len).  The base model
    computes its own loss internally, so labels are used only to
    compute the pairwise loss.  The user ids for positive and
    negative samples are expected to be the same (i.e. both samples
    correspond to the same user).

    Parameters
    ----------
    model : CardLogitSteerModel
        The personalized model containing the base model and the
        personalizing parameters.
    data_loader : iterable
        An iterable over training batches.  See above for expected
        batch structure.
    optimizer : torch.optim.Optimizer
        Optimizer over ``model.P``, ``model.U`` and ``model.user_embeddings``.
    device : torch.device
        Device to run the computations on.
    beta : float, optional
        Scaling factor for the pairwise loss (margin multiplier).

    Returns
    -------
    float
        The average loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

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

        optimizer.zero_grad()

        # Forward pass for positive and negative sequences.
        pos_logits, _ = model(
            input_ids=pos_input_ids,
            attention_mask=None,
            user_ids=pos_user_ids,
            labels=None,
        )
        neg_logits, _ = model(
            input_ids=neg_input_ids,
            attention_mask=None,
            user_ids=neg_user_ids,
            labels=None,
        )

        loss = pairwise_loss(pos_logits, neg_logits, pos_labels, beta=beta)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)