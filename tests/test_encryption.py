"""
Unit tests for AEAD ChaCha20-Poly1305 encryption and decryption.
Verifies:
1. Complete round-trip accuracy
2. Authentication tag verification & tamper rejection
"""

import numpy as np
import pytest
from client.encryption import ChaCha20Encryptor, KeyManager


def test_encryption_decryption_roundtrip():
    encryptor = ChaCha20Encryptor()
    
    weights = {
        "layer1": np.array([[0.1, -0.2], [0.5, 0.9]], dtype=np.float32),
        "bias": np.array([0.01, -0.05], dtype=np.float32)
    }
    
    ciphertext_b64 = encryptor.encrypt_weights(weights)
    assert isinstance(ciphertext_b64, str)
    assert len(ciphertext_b64) > 0
    
    decrypted = encryptor.decrypt_weights(ciphertext_b64)
    assert "layer1" in decrypted
    assert "bias" in decrypted
    np.testing.assert_allclose(decrypted["layer1"], weights["layer1"], atol=1e-5)
    np.testing.assert_allclose(decrypted["bias"], weights["bias"], atol=1e-5)


def test_encryption_tamper_detection():
    encryptor = ChaCha20Encryptor()
    weights = {"W": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    
    packet_b64 = encryptor.encrypt_weights(weights)
    
    # Tamper with the base64 string
    tampered_b64 = packet_b64[:-2] + ("AA" if packet_b64[-2:] != "AA" else "BB")
    
    with pytest.raises(Exception):
        encryptor.decrypt_weights(tampered_b64)
