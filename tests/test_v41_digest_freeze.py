"""Regression lock asserting all v4_1 prompts stay byte-for-byte frozen."""

from __future__ import annotations

import hashlib
from pathlib import Path

from p_accept.proposal import V41P_PROMPT_FILENAMES, load_v41p_prompt_text, v41p_prompt_digest

FROZEN_V41_DIGESTS_AT_9051B98: dict[str, str] = {
    "v41_stage_a_system.md": "438290112826203231b3fddf9d93696e9c7cbeaea978a3115de1e721da5f6cdb",
    "v41_stage_a_user.md": "dbe8047c111154f351cd7f32d35ec34a69500549e0f0975947c60ef711652748",
    "v41_stage_b_credibility_system.md": "5acd3eb1044a2cf7ebcbf787a5cbc2edc7c29542eba28262513cf91aa94a3918",
    "v41_stage_b_overall_system.md": "531b966ba377f9da0db4bda27d5b08ef216470bf083ec5961cf6f1f4ca5c2c5a",
    "v41_stage_b_value_system.md": "72c09b92d7cec3f9d51f66f8652e13cf1ed2ddc6f5df57a2396eb84129619b3a",
    "v41_stage_c_defender_system.md": "60a1fdd612da54fef83e384ce9f119367081db802c459b54575aa947fa121eb2",
    "v41_stage_c_judge_system.md": "38d37c7b6147f333f093d9765bb7e619693949299facfcbebffd5ab80951d8e0",
    "v41_stage_c_prosecutor_system.md": "043ad857c713dab60e6b509302c6366e5c18f1a834533862c8cbd9e1a1481caa",
    "v41_stage_c_user.md": "06a41448731eac3014aed93b2998f0576d5274d2a617cfddbffed673b68f657f",
}


def test_all_v41_prompts_remain_byte_frozen() -> None:
    prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
    for filename, expected_sha in FROZEN_V41_DIGESTS_AT_9051B98.items():
        actual_sha = hashlib.sha256((prompts_dir / filename).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Frozen v4_1 prompt mutated: {filename}"


def test_v41p_prompts_resolve_and_digest_is_stable() -> None:
    assert set(V41P_PROMPT_FILENAMES.keys()) == {
        "v41p_stage_a_addendum",
        "v41p_stage_a_user",
        "v41p_value_prosecutor_system",
        "v41p_value_crosscheck_system",
    }
    for key in V41P_PROMPT_FILENAMES:
        content = load_v41p_prompt_text(key)
        assert len(content) > 200
    assert v41p_prompt_digest() == v41p_prompt_digest()
    assert len(v41p_prompt_digest()) == 12
