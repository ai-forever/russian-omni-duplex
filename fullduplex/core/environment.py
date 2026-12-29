"""Keep provider credentials out of local inference subprocesses."""

import os


def child_environment():
    private = ("_API_KEY", "_CREDENTIALS", "_PROXY_URL", "_SECRET", "_PASSWORD")
    return {
        key: value
        for key, value in os.environ.items()
        if not key.upper().endswith(private)
        and key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
    }
