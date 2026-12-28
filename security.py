"""Local data protection: operator authentication and encryption of biometric data.

Design
------
* A random 256-bit *master key* encrypts all biometric data (face images and embeddings).
* The master key is never stored in clear text. For every operator it is stored wrapped
  (encrypted) with a key derived from that operator's password using PBKDF2-HMAC-SHA256.
* Logging in means successfully unwrapping the master key; a wrong password simply fails
  authentication (Fernet tokens are authenticated), so no password hash is stored at all.
"""
from __future__ import annotations

import base64
import hashlib
import os
from typing import Optional

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

PBKDF2_ITERATIONS = 390_000
MIN_PASSWORD_LENGTH = 8


class AuthenticationError(Exception):
    """Raised when the supplied credentials are wrong."""


def _derive_key(password: str, salt: bytes, iterations: int) -> bytes:
    raw = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, dklen=32)
    return base64.urlsafe_b64encode(raw)


def new_master_key() -> bytes:
    return Fernet.generate_key()


def wrap_master_key(master_key: bytes, password: str) -> tuple[bytes, int, bytes]:
    salt = os.urandom(16)
    wrapped = Fernet(_derive_key(password, salt, PBKDF2_ITERATIONS)).encrypt(master_key)
    return salt, PBKDF2_ITERATIONS, wrapped


def unwrap_master_key(wrapped: bytes, password: str, salt: bytes, iterations: int) -> bytes:
    try:
        return Fernet(_derive_key(password, salt, iterations)).decrypt(wrapped)
    except InvalidToken as exc:
        raise AuthenticationError("Invalid username or password.") from exc


def validate_password_strength(password: str) -> Optional[str]:
    """Return an error message, or None when the password is acceptable."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"The password must contain at least {MIN_PASSWORD_LENGTH} characters."
    if password.isdigit() or password.isalpha():
        return "The password must mix letters with digits or symbols."
    return None


class DataVault:
    """Encrypts and decrypts biometric payloads with the unwrapped master key."""

    def __init__(self, master_key: bytes) -> None:
        self._fernet = Fernet(master_key)

    def encrypt(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def decrypt(self, token: bytes) -> bytes:
        return self._fernet.decrypt(token)

    def encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        return self.encrypt(np.asarray(embedding, dtype=np.float32).tobytes())

    def decrypt_embedding(self, token: bytes) -> np.ndarray:
        return np.frombuffer(self.decrypt(token), dtype=np.float32).copy()
