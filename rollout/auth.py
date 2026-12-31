"""Detached Ed25519 authentication for requests on the private runner network."""

import base64
import hashlib
from pathlib import Path
import secrets
import time


def load_signing_key(path):
    from cryptography.hazmat.primitives.serialization import load_ssh_private_key

    return load_ssh_private_key(Path(path).expanduser().read_bytes(), password=None)


def signature_payload(method, path, timestamp, nonce, body):
    digest = hashlib.sha256(body).hexdigest()
    return "\n".join(["dsarena-rollout-v1", method.upper(), path, timestamp, nonce, digest]).encode("ascii")


def sign_headers(key, method, path, body=b""):
    timestamp = str(int(time.time()))
    nonce = secrets.token_hex(16)
    signature = key.sign(signature_payload(method, path, timestamp, nonce, body))
    return {
        "X-DSArena-Timestamp": timestamp,
        "X-DSArena-Nonce": nonce,
        "X-DSArena-Signature": base64.b64encode(signature).decode("ascii"),
    }
