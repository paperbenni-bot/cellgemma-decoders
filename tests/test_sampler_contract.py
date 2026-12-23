from __future__ import annotations

from typing import Any

import pytest

from cellgemma_stack.llama_client import (
    LlamaServerClient,
    _check_generation_settings,
)
from cellgemma_stack.sampling import SamplingConfig, SeedSchedule


def test_sampling_config_defaults() -> None:
    cfg = SamplingConfig()
    assert cfg.temperature == 0.7
    assert cfg.top_k == 64
    assert cfg.top_p == 0.95
    assert cfg.min_p == 0.0
    assert cfg.max_new_tokens == 8192
    assert cfg.samplers == ("temperature", "top_k", "top_p")
    assert cfg.stop == ("<eos>", "<turn|>")


def test_seed_schedule_matches_reproduction() -> None:
    sched = SeedSchedule(base_seed=1000, m_samples=16)
    assert sched.seed_for(0, 0) == 1000
    assert sched.seed_for(0, 15) == 1015
    assert sched.seed_for(1, 0) == 1100
    assert sched.seed_for(9, 15) == 1915
    # Reproduction uses max(100, m_samples) stride
    assert SeedSchedule(base_seed=1000, m_samples=1).seed_for(2, 0) == 1200


def _valid_params() -> dict[str, Any]:
    return {
        "temperature": 0.7,
        "top_k": 64,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_n_sigma": -1.0,
        "xtc_probability": 0.0,
        "typical_p": 1.0,
        "repeat_penalty": 1.0,
        "dry_multiplier": 0.0,
        "mirostat": 0,
        "samplers": ["temperature", "top_k", "top_p"],
        "n_predict": 8192,
        "seed": 1000,
        "stop": ["<eos>", "<turn|>"],
    }


def test_generation_settings_contract_accepts_valid() -> None:
    _check_generation_settings(
        _valid_params(),
        SamplingConfig(),
        expected_n_predict=8192,
        expected_seed=1000,
        context="test",
    )


def test_generation_settings_contract_rejects_old_server_defaults() -> None:
    p = _valid_params()
    p["min_p"] = 0.05
    p["samplers"] = [
        "penalties",
        "dry",
        "top_n_sigma",
        "top_k",
        "typ_p",
        "top_p",
        "min_p",
        "xtc",
        "temperature",
    ]
    with pytest.raises(RuntimeError) as exc:
        _check_generation_settings(
            p,
            SamplingConfig(),
            expected_n_predict=8192,
            expected_seed=1000,
            context="old",
        )
    msg = str(exc.value)
    assert "min_p" in msg and "samplers" in msg


def test_generation_settings_contract_rejects_wrong_top_k_and_seed() -> None:
    p = _valid_params()
    p["top_k"] = 40
    p["seed"] = 999
    with pytest.raises(RuntimeError) as exc:
        _check_generation_settings(
            p,
            SamplingConfig(),
            expected_n_predict=8192,
            expected_seed=1000,
            context="bad",
        )
    msg = str(exc.value)
    assert "top_k" in msg and "seed" in msg


def test_completion_parsing_maps_stop_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LlamaServerClient("http://127.0.0.1:9")
    gs = _valid_params()
    gs["n_predict"] = 8
    base_resp: dict[str, Any] = {
        "content": "+MYC -CDKN1A",
        "tokens": [900, 277136, 753, 266509],
        "tokens_predicted": 4,
        "tokens_evaluated": 10,
        "generation_settings": gs,
        "prompt": "<bos><|turn>user\nx<turn|>\n<|turn>model\n",
        "stop": True,
        "stop_type": "word",
        "stopping_word": "<turn|>",
        "timings": {},
    }
    monkeypatch.setattr(
        client, "_post_json", lambda path, body, timeout=None: dict(base_resp)
    )
    res = client.completion("x", SamplingConfig(), seed=1000, n_predict=8)
    assert res.finish_reason == "turn"
    assert res.stopped_by_stop_token and res.stopped_by_eos
    assert res.tokens == [900, 277136, 753, 266509]

    limit_resp = dict(base_resp)
    limit_resp.update(
        {"stop_type": "limit", "stopping_word": "", "tokens_predicted": 8, "stop": True}
    )
    monkeypatch.setattr(
        client, "_post_json", lambda path, body, timeout=None: dict(limit_resp)
    )
    res2 = client.completion("x", SamplingConfig(), seed=1000, n_predict=8)
    assert res2.finish_reason == "length"
    assert not res2.stopped_by_eos

    eos_resp = dict(base_resp)
    eos_resp.update(
        {
            "stop_type": "eos",
            "stopping_word": "",
            "tokens_predicted": 2,
            "tokens": [1, 2],
        }
    )
    monkeypatch.setattr(
        client, "_post_json", lambda path, body, timeout=None: dict(eos_resp)
    )
    res3 = client.completion("x", SamplingConfig(), seed=1000, n_predict=8)
    assert res3.finish_reason == "eos"
    assert res3.stopped_by_eos
