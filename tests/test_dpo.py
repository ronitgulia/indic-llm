"""
Unit tests for Direct Preference Optimization (DPO):
  - compute_sequence_logps
  - dpo_loss mathematical properties
  - PreferenceDataset collation and prompt loss masking
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dpo import (  # noqa: E402
    IGNORE_INDEX,
    DPOConfig,
    DPOTrainer,
    PreferenceDataset,
    compute_sequence_logps,
    dpo_loss,
    get_dpo_lr,
)
from model import IndicLLM, ModelConfig  # noqa: E402

MODEL_PATH = "data/tokenizer/indic_spm.model"


def test_dpo_loss_properties():
    # If policy prefers chosen much more than reference does, loss should be small
    # and chosen_rewards > rejected_rewards
    policy_chosen = torch.tensor([-1.0, -2.0])
    policy_rejected = torch.tensor([-5.0, -6.0])
    ref_chosen = torch.tensor([-3.0, -3.0])
    ref_rejected = torch.tensor([-3.0, -3.0])

    loss, c_rewards, r_rewards = dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1
    )

    assert loss.dim() == 0
    assert loss.item() > 0.0
    # Chosen rewards must exceed rejected rewards
    assert (c_rewards > r_rewards).all()


def test_compute_sequence_logps():
    cfg = ModelConfig(vocab_size=50, dim=32, n_layers=1, n_heads=2, n_kv_heads=2, max_seq_len=16)
    model = IndicLLM(cfg)
    model.eval()

    inputs = torch.randint(1, 50, (2, 8))
    # Targets with first 3 tokens masked (-100)
    targets = inputs.clone()
    targets[:, :3] = IGNORE_INDEX

    logps = compute_sequence_logps(model, inputs, targets, ignore_index=IGNORE_INDEX)
    assert logps.shape == (2,)
    # Log probabilities are negative numbers
    assert (logps < 0.0).all()


class MockTokenizer:
    """Deterministic lightweight tokenizer for testing DPO without external files."""

    def __init__(self, vocab_size: int = 100):
        self._vocab_size = vocab_size

    def encode(self, text: str, out_type: type = int) -> list[int]:
        tokens = [abs(hash(tok)) % (self._vocab_size - 4) + 4 for tok in text.split()]
        return tokens or [4]

    def eos_id(self) -> int:
        return 2

    def pad_id(self) -> int:
        return 0

    def bos_id(self) -> int:
        return 1


def test_preference_dataset_mock_tokenizer(tmp_path: Path):
    tok = MockTokenizer()
    data_file = tmp_path / "pref_mock.jsonl"
    records = [
        {
            "prompt": "भारत का राष्ट्रीय पक्षी क्या है?",
            "chosen": "भारत का राष्ट्रीय पक्षी मोर है।",
            "rejected": "मुझे नहीं पता।",
        },
        {
            "instruction": "सूर्य किस दिशा से उगता है?",
            "response_chosen": [{"role": "assistant", "content": "पूर्व दिशा से।"}],
            "response_rejected": [{"role": "assistant", "content": "पश्चिम दिशा से।"}],
        },
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds = PreferenceDataset(str(data_file), tokenizer=tok, max_seq_len=32)
    assert len(ds) == 2

    c_in, c_tgt, r_in, r_tgt = ds[0]
    assert c_in.shape == (32,)
    assert c_tgt.shape == (32,)
    assert r_in.shape == (32,)
    assert r_tgt.shape == (32,)

    # Prompt masked
    assert c_tgt[0].item() == IGNORE_INDEX
    # Unmasked response tokens exist
    assert (c_tgt != IGNORE_INDEX).sum() > 0
    assert (r_tgt != IGNORE_INDEX).sum() > 0


def test_preference_dataset_long_prompt_preserves_response(tmp_path: Path):
    tok = MockTokenizer()
    data_file = tmp_path / "pref_long.jsonl"
    # Prompt with 50 words on max_seq_len=16
    records = [
        {
            "prompt": "बहुत " * 50 + "लंबा प्रश्न है यह बताएं?",
            "chosen": "यह एक संक्षिप्त उत्तर है।",
            "rejected": "गलत उत्तर।",
        }
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds = PreferenceDataset(str(data_file), tokenizer=tok, max_seq_len=16)
    c_in, c_tgt, r_in, r_tgt = ds[0]

    # Must preserve response tokens rather than completely masking targets with -100
    assert (c_tgt != IGNORE_INDEX).sum() > 0
    assert (r_tgt != IGNORE_INDEX).sum() > 0


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="Tokenizer model not found on disk")
def test_preference_dataset(tmp_path: Path):
    import sentencepiece as spm

    tok = spm.SentencePieceProcessor()
    tok.load(MODEL_PATH)

    data_file = tmp_path / "pref.jsonl"
    records = [
        {
            "prompt": "भारत का राष्ट्रीय पक्षी क्या है?",
            "chosen": "भारत का राष्ट्रीय पक्षी मोर है।",
            "rejected": "मुझे नहीं पता।",
        }
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds = PreferenceDataset(str(data_file), tokenizer=tok, max_seq_len=64)
    assert len(ds) == 1

    c_in, c_tgt, r_in, r_tgt = ds[0]
    assert c_in.shape == (64,)
    assert c_tgt.shape == (64,)
    assert r_in.shape == (64,)
    assert r_tgt.shape == (64,)

    # Prompt tokens masked in targets
    assert c_tgt[0].item() == IGNORE_INDEX
    assert r_tgt[0].item() == IGNORE_INDEX

    # Unmasked response tokens exist
    assert (c_tgt != IGNORE_INDEX).sum() > 0
    assert (r_tgt != IGNORE_INDEX).sum() > 0


def test_dpo_loss_label_smoothing_and_validation():
    policy_chosen = torch.tensor([-1.0, -1.5])
    policy_rejected = torch.tensor([-3.0, -3.5])
    ref_chosen = torch.tensor([-2.0, -2.0])
    ref_rejected = torch.tensor([-2.0, -2.0])

    loss_std, _, _ = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, label_smoothing=0.0)
    loss_cdpo, _, _ = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, label_smoothing=0.1)
    assert loss_cdpo.item() > loss_std.item()

    with pytest.raises(ValueError, match="label_smoothing"):
        dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, label_smoothing=0.6)


def test_compute_sequence_logps_average():
    cfg = ModelConfig(vocab_size=50, dim=32, n_layers=1, n_heads=2, n_kv_heads=2, max_seq_len=16)
    model = IndicLLM(cfg)
    model.eval()

    inputs = torch.randint(1, 50, (1, 6))
    targets = inputs.clone()
    targets[:, :2] = IGNORE_INDEX  # 4 active target tokens

    sum_lp = compute_sequence_logps(model, inputs, targets, average_log_prob=False)
    avg_lp = compute_sequence_logps(model, inputs, targets, average_log_prob=True)
    assert torch.allclose(avg_lp, sum_lp / 4.0, atol=1e-5)


def test_dpo_lr_schedule():
    lr_start = get_dpo_lr(0, warmup_steps=10, max_steps=100, base_lr=1e-5, min_lr=1e-6)
    lr_peak = get_dpo_lr(9, warmup_steps=10, max_steps=100, base_lr=1e-5, min_lr=1e-6)
    lr_end = get_dpo_lr(100, warmup_steps=10, max_steps=100, base_lr=1e-5, min_lr=1e-6)

    assert lr_start < lr_peak
    assert abs(lr_peak - 1e-5) < 1e-9
    assert abs(lr_end - 1e-6) < 1e-9


def test_dpo_trainer_ref_parity_and_smoke_train(tmp_path: Path):
    tok = MockTokenizer(vocab_size=64)
    data_file = tmp_path / "dpo_smoke.jsonl"
    out_dir = tmp_path / "dpo_ckpts"
    records = [
        {"prompt": "प्रश्न एक", "chosen": "सही उत्तर एक", "rejected": "गलत एक"},
        {"prompt": "प्रश्न दो", "chosen": "सही उत्तर दो", "rejected": "गलत दो"},
        {"prompt": "प्रश्न तीन", "chosen": "सही उत्तर तीन", "rejected": "गलत तीन"},
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cfg = DPOConfig(
        data_path=str(data_file),
        output_dir=str(out_dir),
        max_seq_len=24,
        vocab_size=64,
        model_dim=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        batch_size=2,
        grad_accumulation_steps=1,
        max_steps=2,
        eval_every=2,
        save_every=2,
        log_every=1,
        warmup_steps=1,
        device="cpu",
    )
    trainer = DPOTrainer(cfg, tokenizer=tok)

    # At initialization, policy and frozen reference weights must be identical
    for p_pol, p_ref in zip(trainer.policy_model.parameters(), trainer.ref_model.parameters()):
        assert torch.equal(p_pol.data, p_ref.data)
        assert not p_ref.requires_grad

    trainer.train()
    ckpt_file = out_dir / "dpo_step_00002.pt"
    assert ckpt_file.exists()
    assert trainer._best_margin > float("-inf")


def test_dpo_config_from_yaml_and_beta_validation(tmp_path: Path):
    yaml_file = tmp_path / "dpo.yaml"
    yaml_file.write_text(
        "model:\n  dim: 256\n  n_layers: 4\ndpo:\n  lr: 2.0e-5\n  beta: 0.2\n",
        encoding="utf-8",
    )
    cfg = DPOConfig.from_yaml(str(yaml_file))
    assert cfg.model_dim == 256
    assert cfg.learning_rate == 2e-5
    assert cfg.n_layers == 4
    assert cfg.beta == 0.2

    t = torch.tensor([-1.0])
    with pytest.raises(ValueError, match="beta"):
        dpo_loss(t, t, t, t, beta=0.0)
