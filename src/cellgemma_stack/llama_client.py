"""HTTP client for a dedicated llama.cpp ``llama serve`` instance with strict sampler checks."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from cellgemma_stack.sampling import SamplingConfig


@dataclass(frozen=True)
class CompletionResult:
    content: str
    tokens: list[int]
    tokens_predicted: int
    tokens_evaluated: int
    finish_reason: str
    stop: bool
    stop_type: str | None
    stopping_word: str | None
    stopped_eos: bool
    stopped_word: bool
    stopped_limit: bool
    truncated: bool
    stopped_by_stop_token: bool
    stopped_by_eos: bool
    elapsed_sec: float
    prompt_returned: str
    generation_settings: dict[str, Any]
    timings: dict[str, Any]


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LlamaServerClient:
    def __init__(
        self, base_url: str = "http://127.0.0.1:8120", *, timeout: float = 7200.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._opener = _opener()

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with self._opener.open(req, timeout=30.0) as resp:
            return json.load(resp)

    def _post_json(
        self, path: str, body: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(
                f"llama server {path} HTTP {exc.code}: {detail}"
            ) from exc

    def health(self) -> dict[str, Any]:
        return self._get_json("/health")

    def props(self) -> dict[str, Any]:
        return self._get_json("/props")

    def tokenize(self, content: str, *, add_special: bool | None = None) -> list[int]:
        body: dict[str, Any] = {"content": content}
        if add_special is not None:
            body["add_special"] = bool(add_special)
        payload = self._post_json("/tokenize", body, timeout=120.0)
        return [int(x) for x in payload["tokens"]]

    def verify_default_settings(
        self, sampling: SamplingConfig, *, expected_ftype: str | None = None
    ) -> dict[str, Any]:
        """Assert server default generation settings match the fixed sampler contract."""
        props = self.props()
        params = props.get("default_generation_settings", {}).get("params", {})
        _check_generation_settings(
            params,
            sampling,
            expected_n_predict=None,
            expected_seed=None,
            context="server default settings",
        )
        if expected_ftype is not None and props.get("model_ftype") != expected_ftype:
            raise RuntimeError(
                f"llama server model_ftype={props.get('model_ftype')!r}, expected {expected_ftype!r}"
            )
        return {
            "model_path": props.get("model_path"),
            "model_alias": props.get("model_alias"),
            "model_ftype": props.get("model_ftype"),
            "n_ctx": props.get("n_ctx")
            or props.get("default_generation_settings", {}).get("n_ctx"),
            "default_params": {
                k: params.get(k)
                for k in (
                    "temperature",
                    "top_k",
                    "top_p",
                    "min_p",
                    "top_n_sigma",
                    "typical_p",
                    "repeat_penalty",
                    "dry_multiplier",
                    "xtc_probability",
                    "mirostat",
                    "samplers",
                )
            },
        }

    def completion(
        self,
        prompt: str,
        sampling: SamplingConfig,
        *,
        seed: int,
        n_predict: int | None = None,
        strict_settings: bool = True,
    ) -> CompletionResult:
        n_pred = int(sampling.max_new_tokens if n_predict is None else n_predict)
        body: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_pred,
            "temperature": sampling.temperature,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "min_p": sampling.min_p,
            "samplers": list(sampling.samplers),
            "seed": int(seed),
            "stop": list(sampling.stop),
            "cache_prompt": False,
            "stream": False,
            "return_tokens": True,
        }
        t0 = time.time()
        resp = self._post_json("/completion", body)
        elapsed = time.time() - t0

        gs = resp.get("generation_settings", {})
        if not isinstance(gs, dict):
            gs = {}
        if strict_settings:
            _check_generation_settings(
                gs,
                sampling,
                expected_n_predict=n_pred,
                expected_seed=seed,
                context="completion response",
            )

        tokens = [int(x) for x in resp.get("tokens", [])]
        tokens_predicted = int(resp.get("tokens_predicted", len(tokens)))
        tokens_evaluated = int(resp.get("tokens_evaluated", 0))
        stop_type_raw = resp.get("stop_type")
        stop_type = str(stop_type_raw).lower() if stop_type_raw is not None else None
        stopping_word_raw = resp.get("stopping_word")
        stopping_word = str(stopping_word_raw) if stopping_word_raw else None
        stopped_eos_raw = resp.get("stopped_eos")
        stopped_word_raw = resp.get("stopped_word")
        stopped_limit_raw = resp.get("stopped_limit")
        truncated = bool(resp.get("truncated", False))
        stop_flag = bool(resp.get("stop", False))

        stopped_eos = (
            bool(stopped_eos_raw) if stopped_eos_raw is not None else stop_type == "eos"
        )
        stopped_word = (
            bool(stopped_word_raw)
            if stopped_word_raw is not None
            else stop_type == "word"
        )
        stopped_limit = (
            bool(stopped_limit_raw)
            if stopped_limit_raw is not None
            else stop_type == "limit"
        )

        if stop_type == "limit" or stopped_limit or truncated:
            finish_reason = "length"
        elif stop_type == "eos" or stopped_eos:
            finish_reason = "eos"
        elif stop_type == "word" or stopped_word:
            word = stopping_word or ""
            if word == "<turn|>":
                finish_reason = "turn"
            elif word == "<eos>":
                finish_reason = "eos"
            else:
                finish_reason = "word"
        elif tokens_predicted >= n_pred:
            finish_reason = "length"
        elif stop_flag and tokens_predicted < n_pred:
            finish_reason = "stop"
        else:
            finish_reason = "unknown"

        stopped_by_stop_token = finish_reason in ("eos", "turn", "word", "stop")
        stopped_by_eos = stopped_by_stop_token and tokens_predicted < n_pred

        return CompletionResult(
            content=str(resp.get("content", "")),
            tokens=tokens,
            tokens_predicted=tokens_predicted,
            tokens_evaluated=tokens_evaluated,
            finish_reason=finish_reason,
            stop=stop_flag,
            stop_type=stop_type,
            stopping_word=stopping_word,
            stopped_eos=stopped_eos,
            stopped_word=stopped_word,
            stopped_limit=stopped_limit,
            truncated=truncated,
            stopped_by_stop_token=stopped_by_stop_token,
            stopped_by_eos=stopped_by_eos,
            elapsed_sec=elapsed,
            prompt_returned=str(resp.get("prompt", "")),
            generation_settings=gs,
            timings=dict(resp.get("timings", {})),
        )


def _close(a: Any, b: float, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _check_generation_settings(
    params: dict[str, Any],
    sampling: SamplingConfig,
    *,
    expected_n_predict: int | None,
    expected_seed: int | None,
    context: str,
) -> None:
    errors: list[str] = []
    if not _close(params.get("temperature"), sampling.temperature, 1e-5):
        errors.append(
            f"temperature={params.get('temperature')} (expected {sampling.temperature})"
        )
    if int(params.get("top_k", -1)) != int(sampling.top_k):
        errors.append(f"top_k={params.get('top_k')} (expected {sampling.top_k})")
    if not _close(params.get("top_p"), sampling.top_p, 1e-5):
        errors.append(f"top_p={params.get('top_p')} (expected {sampling.top_p})")
    if not _close(params.get("min_p"), sampling.min_p, 1e-7):
        errors.append(f"min_p={params.get('min_p')} (expected {sampling.min_p})")
    if not _close(params.get("top_n_sigma"), -1.0, 1e-6):
        errors.append(
            f"top_n_sigma={params.get('top_n_sigma')} (expected -1.0 disabled)"
        )
    if not _close(params.get("xtc_probability"), 0.0, 1e-9):
        errors.append(
            f"xtc_probability={params.get('xtc_probability')} (expected 0.0 disabled)"
        )
    if not _close(params.get("typical_p"), 1.0, 1e-6):
        errors.append(f"typical_p={params.get('typical_p')} (expected 1.0 disabled)")
    if not _close(params.get("repeat_penalty"), 1.0, 1e-6):
        errors.append(
            f"repeat_penalty={params.get('repeat_penalty')} (expected 1.0 disabled)"
        )
    if not _close(params.get("dry_multiplier"), 0.0, 1e-9):
        errors.append(
            f"dry_multiplier={params.get('dry_multiplier')} (expected 0.0 disabled)"
        )
    if int(params.get("mirostat", 0)) != 0:
        errors.append(f"mirostat={params.get('mirostat')} (expected 0 disabled)")
    samplers = params.get("samplers")
    expected_samplers = list(sampling.samplers)
    if samplers != expected_samplers:
        errors.append(f"samplers={samplers} (expected {expected_samplers})")
    if (
        expected_n_predict is not None
        and "n_predict" in params
        and int(params.get("n_predict", -1)) != int(expected_n_predict)
    ):
        errors.append(
            f"n_predict={params.get('n_predict')} (expected {expected_n_predict})"
        )
    if expected_seed is not None and int(params.get("seed", -999999)) != int(
        expected_seed
    ):
        # llama.cpp may report the seed as uint32 or store it; accept exact equality.
        errors.append(f"seed={params.get('seed')} (expected {expected_seed})")
    if "stop" in params:
        stop = [str(x) for x in params.get("stop") or []]
        if stop != list(sampling.stop):
            errors.append(f"stop={stop} (expected {list(sampling.stop)})")
    if errors:
        raise RuntimeError(
            f"llama.cpp sampler contract violation in {context}: " + "; ".join(errors)
        )
