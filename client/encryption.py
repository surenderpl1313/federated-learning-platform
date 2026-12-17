"""
End-to-End AEAD Encryption Utilities for Model Updates.
Uses ChaCha20-Poly1305 (RFC 8439) with 96-bit unique nonces and Poly1305 authentication tags.
Serializes numpy weight updates, encrypts them into authenticated base64 payloads, and verifies integrity.
"""

import os
import json
import base64
import numpy as np
from typing import Dict, Any, Tuple
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305


def serialize_weights(weights: Dict[str, np.ndarray]) -> str:
    """Serializes numpy array dictionary to JSON string."""
    serializable = {k: v.tolist() for k, v in weights.items()}
    return json.dumps(serializable)


def deserialize_weights(json_str: str) -> Dict[str, np.ndarray]:
    """Deserializes JSON string back to numpy array dictionary."""
    data = json.loads(json_str)
    return {k: np.array(v, dtype=np.float32) for k, v in data.items()}


class ChaCha20Encryptor:
    """
    Encrypts and decrypts client model updates with AEAD ChaCha20-Poly1305.
    Provides data confidentiality and cryptographic tamper-proofing.
    """
    def __init__(self, key: bytes = None):
        if key is None:
            self.key = ChaCha20Poly1305.generate_key()
        else:
            self.key = key
        self.cipher = ChaCha20Poly1305(self.key)

    def get_key_b64(self) -> str:
        """Exports the secret key as a base64 encoded string."""
        return base64.b64encode(self.key).decode("utf-8")

    def encrypt_weights(self, weights: Dict[str, np.ndarray], associated_data: bytes = b"") -> str:
        """
        Encrypts a dictionary of model weights/gradients.
        Returns: base64-encoded packet containing nonce (12 bytes) + ciphertext (includes 16-byte Poly1305 tag).
        """
        nonce = os.urandom(12)  # 96-bit nonce
        plaintext = serialize_weights(weights).encode("utf-8")
        ciphertext = self.cipher.encrypt(nonce, plaintext, associated_data)
        
        # Package nonce + ciphertext
        packet = nonce + ciphertext
        return base64.b64encode(packet).decode("utf-8")

    def decrypt_weights(self, encrypted_packet_b64: str, associated_data: bytes = b"") -> Dict[str, np.ndarray]:
        """
        Decrypts an encrypted payload, verifies Poly1305 MAC, and returns numpy weights.
        """
        packet = base64.b64decode(encrypted_packet_b64.encode("utf-8"))
        if len(packet) < 12 + 16:
            raise ValueError("Encrypted packet is too short or malformed.")
            
        nonce = packet[:12]
        ciphertext = packet[12:]
        plaintext = self.cipher.decrypt(nonce, ciphertext, associated_data)
        return deserialize_weights(plaintext.decode("utf-8"))


class KeyManager:
    """
    Simulates secure key management across distributed clients and central aggregator.
    """
    def __init__(self):
        self._keys: Dict[str, bytes] = {}

    def register_client(self, client_id: str) -> str:
        key = ChaCha20Poly1305.generate_key()
        self._keys[client_id] = key
        return base64.b64encode(key).decode("utf-8")

    def get_encryptor(self, client_id: str) -> ChaCha20Encryptor:
        if client_id not in self._keys:
            self.register_client(client_id)
        return ChaCha20Encryptor(self._keys[client_id])
