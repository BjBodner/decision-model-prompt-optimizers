"""Decision-model client: request building, per-item option shuffle, disk cache, spend ledger with a hard cap, and
pluggable backends.

A decision model reads one request, one instruction and K options, and returns one probability per option. Every
option is sent as `name: description` (or the bare name when there is no description) under a neutral positional key
"o000", "o001", ... in a per-item shuffled order; the shuffle is undone before the scores are returned, so a candidate
is never rewarded for an order effect.

Backends
  jev      Jev 1.14 through OpenRouter's System One endpoint (the decision model of every optimization run in the
           paper): model "typesafe/jev-1.14", provider fallbacks disabled, and the served model must be the dated
           pin "typesafe/jev-1.14-20261014" (else the call fails). Key: OPENROUTER_API_KEY (or a file named by
           OPENROUTER_API_KEY_FILE), read at call time.
  gemini   Gemini Decision 1 (transfer test only). Key: GEMINI_API_KEY.
  pplx13   Perplexity pplx-decider-v1.3 (transfer test only). Key: PERPLEXITY_API_KEY.
  random   offline stand-in for dry runs (see core.scorer); makes no request.

Every paid call goes through `call()`, which (1) answers from the disk cache when the identical request was made
before, (2) otherwise asks the run's Ledger whether the estimated cost still fits under the cap, (3) POSTs with
retries on 408/409/429/5xx, caches the raw response and books its cost. Keys are never written to the cache, the
ledger or any log: the cache key is built from the URL and the JSON body only.

A refusal (the model declines to answer one request) raises Refusal; callers record it as an error and do not retry.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("DOPT_CACHE", REPO / "cache"))


class Refusal(RuntimeError):
    """The decision model declined to answer one request."""


class BudgetExceeded(RuntimeError):
    """The next call would take the run past its spend cap."""


class MissingKey(RuntimeError):
    pass


# Decision models. Prices are USD per 1M input tokens (output is not billed for one probability vector).
MODELS = {
    "jev": dict(provider="openrouter", url="https://openrouter.ai/api/v1/systemone", model_id="typesafe/jev-1.14",
                pin="typesafe/jev-1.14-20261014", usd_per_m_in=0.042, key_env="OPENROUTER_API_KEY",
                label="Jev 1.14"),
    "gemini": dict(provider="gemini", url="https://generativelanguage.googleapis.com/v1beta/decisions",
                   model_id="gemini-decision-1", usd_per_m_in=0.10, key_env="GEMINI_API_KEY",
                   label="Gemini Decision 1"),
    "pplx13": dict(provider="systemone", url="https://api.perplexity.ai/v1/decisions", model_id="pplx-decider-v1.3",
                   usd_per_m_in=0.02, key_env="PERPLEXITY_API_KEY", label="pplx-decider-v1.3"),
}
MAX_OPTIONS = 255


def api_key(name: str) -> str:
    """Read an API key at call time: the env var NAME, else the file named by NAME_FILE (used by the ReAPO and FAPO
    launchers, which remove NAME from the optimizer's environment). Never logged, never cached."""
    v = os.environ.get(name, "").strip()
    if not v and os.environ.get(name + "_FILE"):
        v = Path(os.environ[name + "_FILE"]).read_text(encoding="utf-8").strip()
    if not v:
        raise MissingKey(f"{name} is not set. Export it (or {name}_FILE) before a real (non-dry) run.")
    return v


def est_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token). Used only for the pre-call cost check."""
    return max(1, math.ceil(len(text) / 4))


def option_text(name: str, desc: str) -> str:
    return f"{name}: {desc}" if desc else name


def option_keys(k: int) -> list[str]:
    return [f"o{i:03d}" for i in range(k)]


# ------------------------------------------------------------------------------------------------ wire formats
def build_request(model: str, request: str, options: list[str], instruction: str) -> tuple[str, dict, dict]:
    """-> (url, json body, spec). Options are in the SHOWN (already shuffled) order. No secrets in url or body."""
    spec = MODELS[model]
    crit = dict(zip(option_keys(len(options)), options))
    if spec["provider"] == "gemini":
        body = {"model": spec["model_id"], "input": request, "questions": {"intent": {
            "type": "choice", "instructions": instruction, "criteria": crit}}}
    else:                                            # System One wire (OpenRouter, Perplexity)
        body = {"model": spec["model_id"], "state": request, "questions": {"intent": {
            "type": "choice", "instructions": instruction, "criteria": crit}}}
        if spec["provider"] == "openrouter":
            body["provider"] = {"allow_fallbacks": False}
    return spec["url"], body, spec


def headers(model: str) -> dict:
    spec = MODELS[model]
    if spec["provider"] == "gemini":
        return {"x-goog-api-key": api_key(spec["key_env"])}
    return {"Authorization": f"Bearer {api_key(spec['key_env'])}"}


def _answer(resp: dict, name: str = "intent") -> dict:
    a = resp.get("answers", {})
    a = a.get(name) if isinstance(a, dict) else next((x for x in a if x.get("name") == name), None)
    if a is not None and a.get("type") == "refusal":
        raise Refusal(f"refused question {name!r}: {str(a)[:200]}")
    if a is None:
        raise RuntimeError(f"no answer for question {name!r} in response: {str(resp)[:200]}")
    return a


def parse_response(model: str, resp: dict, k: int) -> np.ndarray:
    """-> probabilities (k,) for the options in the order they were shown. A missing key counts as 0."""
    spec = MODELS[model]
    if spec["provider"] == "openrouter":
        served = str(resp.get("model", ""))
        if served not in {spec["pin"], spec["model_id"]}:
            raise RuntimeError(f"pinned {spec['pin']}, OpenRouter served {served or '?'}")
    pr = _answer(resp)["probabilities"]
    if isinstance(pr, list):                         # some hosts return [{value, probability}]
        pr = {str(x.get("value", x.get("label"))): x["probability"] for x in pr}
    extra = set(pr) - set(option_keys(k))
    if extra:
        raise ValueError(f"response has unknown option keys {sorted(extra)[:5]}")
    return np.array([float(pr.get(key, 0.0)) for key in option_keys(k)])


def cost_usd(model: str, resp: dict, est_in: int) -> float:
    """Billed cost: OpenRouter's usage.cost when present, else provider-reported input tokens, else the estimate."""
    spec = MODELS[model]
    u = resp.get("usage") or {}
    if spec["provider"] == "openrouter" and u.get("cost") is not None:
        return float(u["cost"])
    tok = u.get("input_tokens", u.get("total_input_tokens"))
    return (tok if tok is not None else est_in) * spec["usd_per_m_in"] / 1e6


# ------------------------------------------------------------------------------------------------ ledger and cache
class Ledger:
    """Hard spend cap for one scorer plus an append-only spend log (one file per process under <runs>/spend/).
    Thread-safe. `spent_with_prefix` sums earlier runs' lines, so a restarted run keeps its cap."""

    def __init__(self, max_usd: float, label: str, log_dir: Path | None):
        self.max_usd, self.label = float(max_usd), label
        self.spent, self.calls, self.cache_hits = 0.0, 0, 0
        self.lock = threading.Lock()
        self.path = (Path(log_dir) / f"{dt.datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}.jsonl") if log_dir else None

    def check(self, est_usd: float) -> None:
        with self.lock:
            if self.spent + est_usd > self.max_usd + 1e-12:
                raise BudgetExceeded(f"{self.label}: next call (~${est_usd:.5f}) would pass the cap "
                                     f"(${self.spent:.4f} spent of ${self.max_usd:g})")

    def book(self, usd: float, meta: dict) -> None:
        with self.lock:
            self.spent += usd
            self.calls += 1
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": dt.datetime.now().isoformat(timespec="seconds"), "label": self.label,
                                        "usd": round(usd, 8), **meta}) + "\n")

    def summary(self) -> str:
        return (f"{self.label}: {self.calls} paid calls, {self.cache_hits} cache hits, ${self.spent:.4f} spent "
                f"(cap ${self.max_usd:g})")


def spent_with_prefix(log_dir: Path, prefix: str) -> float:
    """Sum of every booked call whose label starts with `prefix` (all processes, all restarts)."""
    tot = 0.0
    for p in sorted(Path(log_dir).glob("*.jsonl")) if Path(log_dir).exists() else []:
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if str(r.get("label", "")).startswith(prefix):
                tot += float(r.get("usd", 0))
    return tot


def cache_path(ns: str, url: str, body: dict, cache_dir: Path = CACHE_DIR) -> Path:
    h = hashlib.sha256(json.dumps({"url": url, "body": body}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return Path(cache_dir) / ns / h[:2] / f"{h}.json"


def post_json(url: str, body: dict, hdr: dict, timeout: float = 120, retries: int = 6) -> dict:
    data = json.dumps(body).encode()
    hdr = {"Content-Type": "application/json", **hdr}
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:600]
            if e.code in (408, 409, 429, 500, 502, 503, 504) and attempt < retries:
                wait = float(e.headers.get("Retry-After") or 0) or min(60.0, 2 ** attempt + random.random())
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url.split('?')[0]}: {msg}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(min(60.0, 2 ** attempt + random.random()))
                continue
            raise RuntimeError(f"network error calling {url.split('?')[0]}: {e}") from None
    raise AssertionError("unreachable")


def call(ns: str, url: str, body: dict, headers_fn, est_usd: float, ledger: Ledger, cost_fn, transport=post_json,
         cache_dir: Path = CACHE_DIR) -> dict:
    """One cached, budget-checked POST. `headers_fn` (which reads the key) is called only for a real network call,
    so a fully cached run needs no key."""
    p = cache_path(ns, url, body, cache_dir)
    if p.exists():
        with ledger.lock:
            ledger.cache_hits += 1
        return json.loads(p.read_text(encoding="utf-8"))["response"]
    ledger.check(est_usd)
    resp = transport(url, body, headers_fn())
    usd = cost_fn(resp)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
    tmp.write_text(json.dumps({"url": url.split("?")[0], "body": body, "response": resp,
                               "saved": dt.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
                   encoding="utf-8")
    try:
        os.replace(tmp, p)
    except PermissionError:                          # another writer put the same answer in place
        if not p.exists():
            raise
        tmp.unlink(missing_ok=True)
    ledger.book(usd, {"ns": ns, "est_usd": round(est_usd, 8)})
    return resp


# ------------------------------------------------------------------------------------------------ the model
class DecisionModel:
    """One backend behind one ledger. logits() returns log-probabilities in the order the options were given."""

    def __init__(self, model: str, ledger: Ledger, transport=None, cache_dir: Path = CACHE_DIR):
        if model not in MODELS:
            raise KeyError(f"unknown decision model {model!r}; one of {sorted(MODELS)}")
        self.model, self.ledger, self.cache_dir = model, ledger, cache_dir
        self.transport = transport or post_json

    def logits(self, request: str, options: list[str], instruction: str) -> np.ndarray:
        k = len(options)
        if k > MAX_OPTIONS:
            raise ValueError(f"at most {MAX_OPTIONS} options per request; got {k}")
        url, body, spec = build_request(self.model, request, options, instruction)
        est_in = est_tokens(request) + est_tokens(instruction) + sum(est_tokens(o) + 8 for o in options)
        est_usd = est_in * spec["usd_per_m_in"] / 1e6
        resp = call(f"decision/{self.model}", url, body, lambda: headers(self.model), est_usd, self.ledger,
                    lambda r: cost_usd(self.model, r, est_in), self.transport, self.cache_dir)
        p = parse_response(self.model, resp, k)
        # vendors round (Jev to about 2 decimals), so sums drift from 1; anything far off is a parsing error
        if not (np.all(np.isfinite(p)) and np.all(p >= 0) and 0.5 < p.sum() < 1.5):
            raise ValueError(f"{self.model}: not a probability vector over {k} options (sum {p.sum():.4f})")
        return np.log(np.clip(p / p.sum(), 1e-12, None))


def shuffled_logits(dm: DecisionModel, request: str, options: list[str], instruction: str, seed: int) -> np.ndarray:
    """Show the options in a seeded order (the seed is fixed by the item), return scores in canonical order."""
    perm = np.random.default_rng(seed).permutation(len(options))
    z = dm.logits(request, [options[k] for k in perm], instruction)
    out = np.empty(len(options))
    out[perm] = z
    return out


def random_logits(key: str, items, n_options: int, gold) -> np.ndarray:
    """Dry-run scorer: random log-probabilities, deterministic in `key` (a hash of the candidate), and 'mostly right'
    (the gold option gets +4 on 9 of 10 items) so the optimizer loops have something to do."""
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    Z = np.random.default_rng(h).normal(size=(len(items), n_options))
    for j, i in enumerate(items):
        if (h + int(i)) % 10:
            Z[j, gold[int(i)]] += 4
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))
