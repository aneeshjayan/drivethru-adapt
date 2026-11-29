"""GRPO for an encoder-decoder ASR model (Whisper), written out explicitly.

TRL's GRPOTrainer targets causal LMs, so for Whisper we implement the loop ourselves.
It's short, and every step is inspectable.

Per batch of B audio clips:
  1. Sample K transcripts per clip from the current policy (temperature sampling).
  2. Score each with a verifiable reward (dta.rl.rewards.asr_reward: entity-weighted).
  3. Group-relative advantage: A = (r - mean_group) / (std_group + eps). No value network
     (that's the difference from PPO), and the baseline comes from the clip's own K samples,
     so a hard clip at 0 dB isn't penalised just for being hard.
  4. Clipped policy-gradient objective over the sampled tokens (PPO-style ratio, clip eps),
     plus a KL penalty to a frozen reference (the SFT model) so RL can't drift into
     degenerate transcripts that game the reward.

Reference trick with PEFT: merge the SFT LoRA into the base weights, then attach a *fresh*
LoRA for RL. `with model.disable_adapter():` is then exactly the SFT reference, with no second
model copy in GPU memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass
class GRPOConfig:
    k: int = 8                 # samples per clip (group size)
    temperature: float = 0.9
    top_p: float = 0.95
    max_new_tokens: int = 128
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    inner_epochs: int = 1      # >1 reuses samples with ratio clipping (PPO-style)
    adv_eps: float = 1e-4


def group_advantages(rewards: torch.Tensor, k: int, eps: float = 1e-4) -> torch.Tensor:
    """rewards: (B*K,) laid out clip-major -> (B*K,) normalised within each clip's group."""
    r = rewards.view(-1, k)
    a = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True, unbiased=False) + eps)
    return a.view(-1)


def completion_mask(seqs: torch.Tensor, special_ids: set[int], eos_id: int) -> torch.Tensor:
    """1 for tokens the policy chose: non-special text tokens + the first EOS. Excludes the
    forced decoder prompt (<|startoftranscript|><|en|><|transcribe|><|notimestamps|>) and padding."""
    tgt = seqs[:, 1:]
    mask = torch.ones_like(tgt, dtype=torch.float)
    for sid in special_ids:
        mask[tgt == sid] = 0.0
    is_eos = tgt == eos_id
    first_eos = is_eos & (is_eos.cumsum(dim=1) == 1)
    mask[first_eos] = 1.0
    after = (is_eos.cumsum(dim=1) - is_eos.long()) > 0   # strictly after first EOS
    mask[after] = 0.0
    return mask


def token_logprobs(model, feats: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    out = model(input_features=feats, decoder_input_ids=seqs[:, :-1])
    logp = F.log_softmax(out.logits.float(), dim=-1)
    return logp.gather(-1, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, clip_eps, kl_beta):
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    # k3 KL estimator (unbiased, non-negative): exp(ref - logp) - (ref - logp) - 1
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1
    per_tok = pg + kl_beta * kl
    per_seq = (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)
    return per_seq.mean(), (kl * mask).sum() / mask.sum().clamp(min=1)


def grpo_step(model, optimizer, feats: torch.Tensor, refs: list[str], decode: Callable[[torch.Tensor], list[str]],
              reward_fn: Callable[[str, str], float], special_ids: set[int], eos_id: int,
              cfg: GRPOConfig, gen_kwargs: dict | None = None) -> dict:
    """One GRPO update on a batch. feats: (B, n_mels, T). refs: B reference transcripts."""
    gen_kwargs = gen_kwargs or {}
    model.eval()
    with torch.no_grad():
        seqs = model.generate(input_features=feats, do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                              num_return_sequences=cfg.k, max_new_tokens=cfg.max_new_tokens, **gen_kwargs)
        if not torch.is_tensor(seqs):
            seqs = seqs.sequences
        # some transformers versions strip the decoder start token from Whisper outputs
        start = getattr(getattr(model, "config", None), "decoder_start_token_id", None)
        if start is not None and not bool((seqs[:, 0] == start).all()):
            seqs = torch.cat([torch.full_like(seqs[:, :1], start), seqs], dim=1)
        hyps = decode(seqs)
        rewards = torch.tensor([reward_fn(refs[i // cfg.k], h) for i, h in enumerate(hyps)], dtype=torch.float)
        adv = group_advantages(rewards, cfg.k, cfg.adv_eps).to(seqs.device)
        feats_k = feats.repeat_interleave(cfg.k, dim=0)
        mask = completion_mask(seqs, special_ids, eos_id)
        old_logp = token_logprobs(model, feats_k, seqs)
        if hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                ref_logp = token_logprobs(model, feats_k, seqs)
        else:
            ref_logp = old_logp.clone()
    model.train()
    stats = {}
    for _ in range(cfg.inner_epochs):
        logp = token_logprobs(model, feats_k, seqs)
        loss, kl = grpo_loss(logp, old_logp, ref_logp, adv, mask, cfg.clip_eps, cfg.kl_beta)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        stats = {"loss": float(loss), "kl": float(kl)}
    stats.update(reward_mean=float(rewards.mean()), reward_std=float(rewards.std()),
                 reward_best_of_k=float(rewards.view(-1, cfg.k).max(1).values.mean()),
                 frac_zero_adv_groups=float((rewards.view(-1, cfg.k).std(1) < 1e-6).float().mean()))
    return stats
