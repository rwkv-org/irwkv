// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use crypto_secretbox::XSalsa20Poly1305;
use crypto_secretbox::aead::{Aead, KeyInit};
use openssl::symm::{Cipher, decrypt_aead};
use sha2::{Digest, Sha256};

/// LiteLLM v1.113.5 stores versioned GCM values and unmarked PyNaCl boxes.
pub fn decrypt_litellm_value(value: &str, signing_key: &str) -> Option<String> {
    if let Some(encoded) = value.strip_prefix("v2:gcm:") {
        let sealed = URL_SAFE_NO_PAD.decode(encoded.trim_end_matches('=')).ok()?;
        let (nonce, data) = sealed.split_at_checked(12)?;
        let (ciphertext, tag) = data.split_at(data.len().checked_sub(16)?);
        let plaintext = decrypt_aead(
            Cipher::aes_256_gcm(),
            &Sha256::digest(signing_key),
            Some(nonce),
            &[],
            ciphertext,
            tag,
        )
        .ok()?;
        return String::from_utf8(plaintext).ok();
    }

    // Unversioned fields can be plaintext, including valid base64 strings.
    Some(decrypt_legacy(value, signing_key).unwrap_or_else(|| value.to_owned()))
}

fn decrypt_legacy(value: &str, signing_key: &str) -> Option<String> {
    let encoded = value.trim_end_matches('=');
    let sealed = URL_SAFE_NO_PAD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .ok()?;
    let (nonce, data) = sealed.split_at_checked(24)?;
    // PyNaCl's combined box places the authenticator before the ciphertext.
    let cipher = XSalsa20Poly1305::new(&Sha256::digest(signing_key));
    String::from_utf8(cipher.decrypt(nonce.into(), data).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn litellm_python_ciphertexts() {
        // SecretBox.encrypt and AESGCM.encrypt with bytes(range(n)) nonces.
        let legacy = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYX0UNrtdBXcD_d4eIGm77A_HygjrqgMyoA3g==";
        let gcm = "v2:gcm:AAECAwQFBgcICQoLQvbkJnI5plgfOQ146QUPqXYvNLuiW6GOkKEEMhI=";
        for value in [legacy, &legacy.replace('_', "/")] {
            assert_eq!(
                decrypt_litellm_value(value, "test-only").as_deref(),
                Some("synthetic")
            );
        }
        for value in [gcm, gcm.trim_end_matches('=')] {
            assert_eq!(
                decrypt_litellm_value(value, "test-only").as_deref(),
                Some("openai/测试")
            );
        }
        assert!(decrypt_litellm_value(gcm, "wrong").is_none());
        assert!(decrypt_litellm_value("v2:gcm:AQID", "test-only").is_none());
    }

    #[test]
    fn unmarked_plaintext_survives_decode_and_authentication_failures() {
        for value in ["http://localhost/v1", "text", &"a".repeat(64)] {
            assert_eq!(
                decrypt_litellm_value(value, "test-only").as_deref(),
                Some(value)
            );
        }
    }
}
