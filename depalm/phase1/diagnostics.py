"""Diagnostics required by the processed visual-knowledge transfer protocol."""

import torch
import torch.nn.functional as F


def effective_rank(tokens: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Entropy effective rank for each [tokens, hidden] representation."""
    centered = tokens.float() - tokens.float().mean(dim=-2, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    probabilities = singular_values / singular_values.sum(dim=-1, keepdim=True).clamp_min(eps)
    entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum(dim=-1)
    return entropy.exp()


def mean_off_diagonal_cosine(tokens: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(tokens.float(), dim=-1)
    similarities = normalized @ normalized.transpose(-1, -2)
    n_tokens = similarities.shape[-1]
    if n_tokens < 2:
        return similarities.new_zeros(similarities.shape[0])
    diagonal = torch.diagonal(similarities, dim1=-2, dim2=-1).sum(dim=-1)
    return (similarities.sum(dim=(-2, -1)) - diagonal) / (n_tokens * (n_tokens - 1))


def representation_diagnostics(projected: torch.Tensor, wrong_projected=None) -> dict:
    result = {
        "projected_token_count": projected.shape[-2],
        "projected_hidden_dim": projected.shape[-1],
        "projected_norm": projected.float().norm(dim=-1).mean().item(),
        "projected_pairwise_similarity": mean_off_diagonal_cosine(projected).mean().item(),
        "projected_effective_rank": effective_rank(projected).mean().item(),
    }
    if wrong_projected is not None:
        if wrong_projected.shape != projected.shape:
            raise ValueError("Correct/wrong representations must have equal shapes")
        result["correct_wrong_distance"] = (
            projected.float() - wrong_projected.float()
        ).flatten(1).norm(dim=-1).mean().item()
    return result
