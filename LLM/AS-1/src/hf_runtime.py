
"""Central Hugging Face online/offline execution manager."""

import os
import requests

_OFFLINE = False
_OFFLINE_REASON = None


def switch_to_offline(reason: str) -> None:
    """Switch all subsequent Hugging Face loading operations to local cache."""
    global _OFFLINE, _OFFLINE_REASON

    _OFFLINE = True
    _OFFLINE_REASON = reason

    os.environ["HF_HUB_OFFLINE"] = "1"

    print(f"\n[HF MODE] Switching to OFFLINE mode: {reason}")


def is_offline() -> bool:
    return _OFFLINE


def get_status() -> dict:
    return {
        "mode": "OFFLINE" if _OFFLINE else "ONLINE",
        "reason": _OFFLINE_REASON
    }


def initialize(timeout: int = 10) -> dict:

    if _OFFLINE:
        return get_status()

    """Try Hugging Face online access once at startup."""

    try:
        response = requests.get(
            "https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct",
            timeout=timeout
        )

        if response.ok:
            print("[HF MODE] Online access available.")
            return get_status()

        switch_to_offline(f"HTTP {response.status_code}")

    except requests.exceptions.RequestException as exc:
        switch_to_offline(f"{type(exc).__name__}: {exc}")

    return get_status()


def is_network_error(exc: Exception) -> bool:
    """Identify connection-related failures, not model or GPU errors."""

    message = f"{type(exc).__name__}: {exc}".lower()

    indicators = (
        "407",
        "proxy",
        "connection error",
        "connection refused",
        "connection reset",
        "connection aborted",
        "timed out",
        "timeout",
        "name resolution",
        "temporary failure in name resolution",
        "network is unreachable",
        "offline mode",
        "couldn't connect",
        "cannot connect",
        "failed to establish a new connection",
        "max retries exceeded",
    )

    return any(item in message for item in indicators)


def hf_load(loader, *args, **kwargs):
    """
    Try normal Hugging Face loading first.
    On network failure, switch to local-cache-only loading.
    """

    if _OFFLINE:
        kwargs["local_files_only"] = True
        return loader(*args, **kwargs)

    try:
        return loader(*args, **kwargs)

    except Exception as online_error:

        if not is_network_error(online_error):
            raise

        switch_to_offline(
            f"{type(online_error).__name__}: {online_error}"
        )

        try:
            kwargs["local_files_only"] = True
            return loader(*args, **kwargs)

        except Exception as offline_error:
            raise RuntimeError(
                "Hugging Face online access failed and offline loading "
                "also failed. Verify that the required model files "
                "exist in the local Hugging Face cache.\n"
                f"Online error: {online_error}\n"
                f"Offline error: {offline_error}"
            ) from offline_error
