"""One credential authority and privacy-preserving diagnostics for AI calls.

No secret values, exception messages, payloads, or user questions are logged.
The environment is the only supported OpenAI credential source.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import hashlib
import logging
import os
from pathlib import Path
import re
import tomllib
from threading import Lock

_LOG = logging.getLogger(__name__)
_EVENTS = ContextVar("epicounty_runtime_events", default=None)
_FINGERPRINT_LOCK = Lock()
_LAST_FINGERPRINT = None


class RuntimeConfigurationError(RuntimeError):
    pass


def _secret_paths():
    paths = [Path.home() / ".streamlit/secrets.toml",
             Path.cwd() / ".streamlit/secrets.toml",
             Path(__file__).resolve().parents[1] / ".streamlit/secrets.toml"]
    try:
        from streamlit import config
        paths.extend(Path(p).expanduser() for p in config.get_option("secrets.files"))
    except ImportError:
        pass
    except Exception:
        raise RuntimeConfigurationError("Cannot verify Streamlit secret configuration.") from None
    return tuple(dict.fromkeys(paths))


def validate_configuration(*, require_key=False, secret_paths=None):
    """Inspect without triggering Streamlit's secret-to-environment injection."""
    for path in _secret_paths() if secret_paths is None else secret_paths:
        try:
            with Path(path).open("rb") as stream:
                secrets = tomllib.load(stream)
        except FileNotFoundError:
            continue
        except Exception:
            raise RuntimeConfigurationError("Cannot verify Streamlit secret configuration.") from None
        if "OPENAI_API_KEY" in secrets:
            raise RuntimeConfigurationError("Conflicting OpenAI credential source; use the service environment only.")
    key = os.environ.get("OPENAI_API_KEY")
    if key is not None and (not key or any(c.isspace() for c in key)):
        raise RuntimeConfigurationError("Invalid OpenAI credential configuration.")
    if require_key and not key:
        raise RuntimeConfigurationError("OpenAI credential is not configured.")
    return key


def _model(value):
    # Only approved public model-family identifiers; never arbitrary SDK fields.
    return value if isinstance(value, str) and re.fullmatch(
        r"(?:gpt-[0-9][a-z0-9.\-]{0,60}|o[1-9][a-z0-9.\-]{0,60})", value
    ) else None


def record_event(stage, *, model=None, response=None, error=None):
    event = {"stage": stage, "configured_model": _model(model),
             "reported_model": _model(getattr(response, "model", None))}
    if error is not None:
        # Follow explicit wrapping to the originating SDK error; no message access.
        chain = []
        while error is not None and len(chain) < 8 and all(error is not e for e in chain):
            chain.append(error)
            error = error.__cause__
        root = next((e for e in chain if type(getattr(e, "status_code", None)) is int
                     or type(e).__module__.startswith("openai")), chain[-1])
        name = type(root).__name__
        event["exception_class"] = name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,80}", name) else "UnknownError"
        status = getattr(root, "status_code", None)
        event["http_status"] = status if type(status) is int and 100 <= status <= 599 else None
    events = _EVENTS.get()
    if events is not None:
        events.append(event)
    if "exception_class" in event:
        _LOG.warning("EpiCounty diagnostic: %s", event)
    return event


def make_openai_client(factory, *, stage, model):
    try:
        key = validate_configuration(require_key=True)
        # Explicit key binding prevents later implicit SDK lookup from a changed env.
        client = factory(api_key=key)
    except Exception as exc:
        record_event(stage, model=model, error=exc)
        raise RuntimeConfigurationError("OpenAI client configuration failed.") from exc
    # Emit once per credential change at a default-visible journal level.
    # The short one-way fingerprint identifies configuration, not the key.
    fingerprint = hashlib.sha256(key.encode()).hexdigest()[:12]
    global _LAST_FINGERPRINT
    with _FINGERPRINT_LOCK:
        if _LAST_FINGERPRINT != fingerprint:
            _LOG.warning("EpiCounty credential source=environment fingerprint=%s", fingerprint)
            _LAST_FINGERPRINT = fingerprint
    return client


def diagnostic_scope(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        token = _EVENTS.set([])
        try:
            return fn(*args, **kwargs)
        finally:
            _EVENTS.reset(token)
    return wrapped


def current_events():
    return tuple(dict(event) for event in (_EVENTS.get() or ()))
