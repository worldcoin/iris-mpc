use alkali::{
    asymmetric::seal::{curve25519xsalsa20poly1305 as sealedbox, SealError},
    AlkaliError,
};
use aws_sdk_secretsmanager::{
    error::SdkError, operation::get_secret_value::GetSecretValueError,
    Client as SecretsManagerClient,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{fmt, string::FromUtf8Error};
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

const CURRENT_SECRET_LABEL: &str = "AWSCURRENT";
const PREVIOUS_SECRET_LABEL: &str = "AWSPREVIOUS";
const QUANTUM_BOX_SEED_LENGTH: usize = 32;

#[derive(Error, Debug)]
pub enum SharesDecodingError {
    #[error("Secrets Manager error: {0}")]
    SecretsManagerError(#[from] Box<SdkError<GetSecretValueError>>),
    #[error("Secret string not found")]
    SecretStringNotFound,
    #[error(transparent)]
    RequestError(#[from] reqwest::Error),
    #[error("Decoding error: {0}")]
    DecodingError(#[from] base64::DecodeError),
    #[error("Parsing bytes to UTF8 error")]
    DecodedShareParsingToUTF8Error(#[from] FromUtf8Error),
    #[error("Parsing key error")]
    ParsingKeyError,
    #[error("Sealed box library error")]
    CryptoError(#[from] AlkaliError),
    #[error("Sealed box open error")]
    SealedBoxOpenError,
    #[error("Quantum box open error")]
    QuantumBoxOpenError,
    #[error("Public key not found error")]
    PreviousKeyNotFound,
    #[error("Previous key not found error")]
    PublicKeyNotFound,
    #[error("Private key not found error")]
    PrivateKeyNotFound,
    #[error("Base64 decoding error")]
    Base64DecodeError,
    #[error("Received error message from server: [{}] {}", .status, .message)]
    ResponseContent {
        status: reqwest::StatusCode,
        url: String,
        message: String,
    },
    #[error("Received error message from S3 for key {}: {}", .key, .message)]
    S3ResponseContent { key: String, message: String },
    #[error(transparent)]
    SerdeError(#[from] serde_json::error::Error),
    #[error(transparent)]
    PresigningConfigError(#[from] aws_sdk_s3::presigning::PresigningConfigError),
    #[error(transparent)]
    PresignedRequestError(
        #[from] Box<aws_sdk_s3::error::SdkError<aws_sdk_s3::operation::get_object::GetObjectError>>,
    ),
    #[error("Upload share file error")]
    UploadS3Error,
}

impl SharesDecodingError {
    pub(crate) fn is_resource_not_found(&self) -> bool {
        matches!(
            self,
            Self::SecretsManagerError(err)
                if matches!(
                    err.as_ref(),
                    SdkError::ServiceError(service_err)
                        if service_err.err().is_resource_not_found_exception()
                )
        )
    }
}

impl From<SdkError<GetSecretValueError>> for SharesDecodingError {
    fn from(value: SdkError<GetSecretValueError>) -> Self {
        Self::SecretsManagerError(Box::new(value))
    }
}

impl From<aws_sdk_s3::error::SdkError<aws_sdk_s3::operation::get_object::GetObjectError>>
    for SharesDecodingError
{
    fn from(
        value: aws_sdk_s3::error::SdkError<aws_sdk_s3::operation::get_object::GetObjectError>,
    ) -> Self {
        Self::PresignedRequestError(Box::new(value))
    }
}

/// Loaded once and shared by server tasks through `Arc`; secret bytes are not cloned.
/// Explicit zeroization requires exclusive access. Drop wipes the last owner's keys.
#[derive(Debug)]
pub struct SharesEncryptionKeyPairs {
    pub current_key_pair: SharesEncryptionKeyPair,
    pub previous_key_pair: Option<SharesEncryptionKeyPair>,
    pub quantum_box_key_pairs: Option<QuantumBoxKeyPairs>,
}

impl Zeroize for SharesEncryptionKeyPairs {
    fn zeroize(&mut self) {
        self.current_key_pair.zeroize();
        self.previous_key_pair.zeroize();
        self.quantum_box_key_pairs.zeroize();
    }
}

impl Drop for SharesEncryptionKeyPairs {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl SharesEncryptionKeyPairs {
    pub async fn from_storage(
        client: SecretsManagerClient,
        environment: &str,
        party_id: &usize,
    ) -> Result<Self, SharesDecodingError> {
        Self::from_storage_with_quantum_box(client.clone(), client, environment, party_id, false)
            .await
    }

    pub async fn from_storage_with_quantum_box(
        ecdh_client: SecretsManagerClient,
        quantum_box_client: SecretsManagerClient,
        environment: &str,
        party_id: &usize,
        require_quantum_box: bool,
    ) -> Result<Self, SharesDecodingError> {
        let ecdh_secret_id = ecdh_private_key_secret_id(environment, party_id);
        let current_sk_b64_string =
            download_secret_from_asm(&ecdh_client, &ecdh_secret_id, CURRENT_SECRET_LABEL).await?;

        let previous_sk_b64_string =
            download_secret_from_asm(&ecdh_client, &ecdh_secret_id, PREVIOUS_SECRET_LABEL).await?;

        let quantum_box_key_pairs = QuantumBoxKeyPairs::from_storage(
            quantum_box_client,
            environment,
            party_id,
            require_quantum_box,
        )
        .await?;

        let key_pairs = SharesEncryptionKeyPairs::from_b64_private_key_strings(
            current_sk_b64_string,
            previous_sk_b64_string,
        )?;

        Ok(key_pairs.with_quantum_box_key_pairs(quantum_box_key_pairs))
    }

    pub fn from_b64_private_key_strings(
        current_sk_b64_string: String,
        previous_sk_b64_string: String,
    ) -> Result<Self, SharesDecodingError> {
        let current_key_pair =
            SharesEncryptionKeyPair::from_b64_private_key_string(current_sk_b64_string)?;
        if previous_sk_b64_string.is_empty() {
            return Ok(SharesEncryptionKeyPairs {
                current_key_pair,
                previous_key_pair: None,
                quantum_box_key_pairs: None,
            });
        }

        let previous_key_pair =
            SharesEncryptionKeyPair::from_b64_private_key_string(previous_sk_b64_string)?;
        Ok(SharesEncryptionKeyPairs {
            current_key_pair,
            previous_key_pair: Some(previous_key_pair),
            quantum_box_key_pairs: None,
        })
    }

    pub fn with_quantum_box_key_pairs(
        mut self,
        quantum_box_key_pairs: Option<QuantumBoxKeyPairs>,
    ) -> Self {
        self.quantum_box_key_pairs = quantum_box_key_pairs;
        self
    }
}

#[derive(Debug)]
pub struct QuantumBoxKeyPairs {
    pub current_key_pair: QuantumBoxKeyPair,
    pub previous_key_pair: Option<QuantumBoxKeyPair>,
}

impl Zeroize for QuantumBoxKeyPairs {
    fn zeroize(&mut self) {
        self.current_key_pair.zeroize();
        self.previous_key_pair.zeroize();
    }
}

impl Drop for QuantumBoxKeyPairs {
    fn drop(&mut self) {
        self.zeroize();
    }
}

pub(crate) enum QuantumBoxOpenOutcome {
    Opened {
        plaintext: Vec<u8>,
        is_current: bool,
    },
    /// Ciphertext does not carry a valid Quantum Box header/encapsulation framing
    /// (for example, a legacy Curve25519 sealed box).
    NotQuantumBox,
    /// Ciphertext matched Quantum Box framing, but could not be opened by any
    /// configured Quantum Box secret key.
    OpenFailed,
}

impl QuantumBoxKeyPairs {
    pub async fn from_storage(
        client: SecretsManagerClient,
        environment: &str,
        party_id: &usize,
        required: bool,
    ) -> Result<Option<Self>, SharesDecodingError> {
        let secret_id = quantum_box_private_key_secret_id(environment, party_id);
        let current_seed_b64 = match download_secret_from_asm(
            &client,
            &secret_id,
            CURRENT_SECRET_LABEL,
        )
        .await
        {
            Ok(seed) => seed,
            Err(e) if !required && e.is_resource_not_found() => {
                tracing::warn!(
                    secret_id = %secret_id,
                    "Quantum Box private key secret not found; continuing with legacy ECDH decryption only"
                );
                return Ok(None);
            }
            Err(e) => return Err(e),
        };

        let previous_seed_b64 = match download_secret_from_asm(
            &client,
            &secret_id,
            PREVIOUS_SECRET_LABEL,
        )
        .await
        {
            Ok(seed) => Some(seed),
            Err(e) if e.is_resource_not_found() => {
                tracing::warn!(
                    secret_id = %secret_id,
                    version_stage = PREVIOUS_SECRET_LABEL,
                    "Previous Quantum Box private key version not found; continuing with current Quantum Box key only"
                );
                None
            }
            Err(e) => return Err(e),
        };

        let key_pairs = Self::from_b64_seed_strings(current_seed_b64, previous_seed_b64)?;
        tracing::info!(
            secret_id = %secret_id,
            has_previous_key = key_pairs.previous_key_pair.is_some(),
            "Loaded Quantum Box share decryption keys"
        );
        Ok(Some(key_pairs))
    }

    pub fn from_b64_seed_strings(
        current_seed_b64: String,
        previous_seed_b64: Option<String>,
    ) -> Result<Self, SharesDecodingError> {
        let current_key_pair = QuantumBoxKeyPair::from_b64_seed_string(current_seed_b64)?;
        let previous_key_pair = match previous_seed_b64 {
            Some(prev) if !prev.is_empty() => Some(QuantumBoxKeyPair::from_b64_seed_string(prev)?),
            _ => None,
        };
        Ok(Self {
            current_key_pair,
            previous_key_pair,
        })
    }

    pub(crate) fn try_open(&self, code: &[u8]) -> QuantumBoxOpenOutcome {
        match self.current_key_pair.try_unseal(code) {
            Ok(plaintext) => QuantumBoxOpenOutcome::Opened {
                plaintext,
                is_current: true,
            },
            Err(
                quantum_box::Error::EmptyCiphertext
                | quantum_box::Error::Decode
                | quantum_box::Error::UnsupportedVersion(_)
                | quantum_box::Error::UnsupportedSuite,
            ) => QuantumBoxOpenOutcome::NotQuantumBox,
            Err(_) => {
                if let Some(previous) = &self.previous_key_pair {
                    if let Ok(plaintext) = previous.try_unseal(code) {
                        return QuantumBoxOpenOutcome::Opened {
                            plaintext,
                            is_current: false,
                        };
                    }
                }
                QuantumBoxOpenOutcome::OpenFailed
            }
        }
    }
}

pub struct QuantumBoxKeyPair {
    secret_key: Option<quantum_box::SecretKey>,
}

impl fmt::Debug for QuantumBoxKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantumBoxKeyPair")
            .field("configured", &self.secret_key.is_some())
            .finish_non_exhaustive()
    }
}

impl Zeroize for QuantumBoxKeyPair {
    fn zeroize(&mut self) {
        // Dropping `quantum_box::SecretKey` invokes its `ZeroizeOnDrop` impl,
        // wiping the underlying `x_wing::DecapsulationKey`.
        self.secret_key = None;
    }
}

impl Drop for QuantumBoxKeyPair {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl QuantumBoxKeyPair {
    pub fn from_b64_seed_string(seed_b64: String) -> Result<Self, SharesDecodingError> {
        let seed_b64 = Zeroizing::new(seed_b64);
        let seed_bytes = Zeroizing::new(STANDARD.decode(seed_b64.as_bytes())?);
        if seed_bytes.len() != QUANTUM_BOX_SEED_LENGTH {
            return Err(SharesDecodingError::ParsingKeyError);
        }
        let mut seed = Zeroizing::new([0u8; QUANTUM_BOX_SEED_LENGTH]);
        seed.copy_from_slice(&seed_bytes);
        Ok(Self {
            secret_key: Some(quantum_box::SecretKey::from_seed(&seed)),
        })
    }

    pub fn public_key(&self) -> Result<quantum_box::PublicKey, SharesDecodingError> {
        self.secret_key
            .as_ref()
            .map(quantum_box::SecretKey::public_key)
            .ok_or(SharesDecodingError::PrivateKeyNotFound)
    }

    pub fn open_quantum_box(&self, code: &[u8]) -> Result<Vec<u8>, SharesDecodingError> {
        self.try_unseal(code)
            .map_err(|_| SharesDecodingError::QuantumBoxOpenError)
    }

    pub(crate) fn try_unseal(&self, code: &[u8]) -> Result<Vec<u8>, quantum_box::Error> {
        let Some(secret_key) = self.secret_key.as_ref() else {
            return Err(quantum_box::Error::Unseal);
        };
        quantum_box::SecretKey::unseal(secret_key, code, None)
    }
}

pub struct SharesEncryptionKeyPair {
    keypair: sealedbox::Keypair,
}

impl fmt::Debug for SharesEncryptionKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharesEncryptionKeyPair")
            .field("pk", &self.keypair.public_key)
            .finish_non_exhaustive()
    }
}

impl Zeroize for SharesEncryptionKeyPair {
    fn zeroize(&mut self) {
        self.keypair.public_key.zeroize();
        self.keypair.private_key.as_mut().zeroize();
    }
}

impl Drop for SharesEncryptionKeyPair {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl SharesEncryptionKeyPair {
    pub fn from_b64_private_key_string(sk: String) -> Result<Self, SharesDecodingError> {
        let sk = Zeroizing::new(sk);
        let sk_bytes = Zeroizing::new(STANDARD.decode(sk.as_bytes())?);
        if sk_bytes.len() != sealedbox::PRIVATE_KEY_LENGTH {
            return Err(SharesDecodingError::ParsingKeyError);
        }
        let private_key = sealedbox::PrivateKey::try_from(sk_bytes.as_slice())?;
        let public_key = private_key.public_key()?;
        Ok(Self {
            keypair: sealedbox::Keypair {
                public_key,
                private_key,
            },
        })
    }

    pub fn open_sealed_box(&self, code: Vec<u8>) -> Result<Vec<u8>, SharesDecodingError> {
        self.open_sealed_box_slice(&code)
    }

    pub(crate) fn open_sealed_box_slice(
        &self,
        code: &[u8],
    ) -> Result<Vec<u8>, SharesDecodingError> {
        let plaintext_length = code
            .len()
            .checked_sub(sealedbox::OVERHEAD_LENGTH)
            .ok_or(SharesDecodingError::SealedBoxOpenError)?;
        let mut plaintext = Zeroizing::new(vec![0; plaintext_length]);
        sealedbox::decrypt(code, &self.keypair, &mut plaintext).map_err(|error| {
            if error == AlkaliError::SealError(SealError::DecryptionFailed) {
                SharesDecodingError::SealedBoxOpenError
            } else {
                SharesDecodingError::CryptoError(error)
            }
        })?;
        Ok(std::mem::take(&mut *plaintext))
    }
}

fn ecdh_private_key_secret_id(env: &str, party_id: &usize) -> String {
    format!("{}/iris-mpc/ecdh-private-key-{}", env, party_id)
}

fn quantum_box_private_key_secret_id(env: &str, party_id: &usize) -> String {
    format!("{}/iris-mpc/quantum-box-private-key-{}", env, party_id)
}

async fn download_secret_from_asm(
    client: &SecretsManagerClient,
    secret_id: &str,
    version_stage: &str,
) -> Result<String, SharesDecodingError> {
    tracing::info!(
        secret_id = %secret_id,
        version_stage = %version_stage,
        region = ?client.config().region().map(|r| r.as_ref()),
        "Downloading private key from Secrets Manager"
    );
    match client
        .get_secret_value()
        .secret_id(secret_id)
        .version_stage(version_stage)
        .send()
        .await
    {
        Ok(secret_key_output) => match secret_key_output.secret_string {
            Some(data) => Ok(data),
            None => Err(SharesDecodingError::SecretStringNotFound),
        },
        Err(e) => Err(e.into()),
    }
}

pub async fn download_public_key(
    base_url: String,
    node_id: String,
) -> Result<String, SharesDecodingError> {
    let client = reqwest::Client::new();
    let url: String = format!("{}/public-key-{}", base_url, node_id);
    let response = client.get(url.clone()).send().await;
    match response {
        Ok(response) => {
            if response.status().is_success() {
                let body = response.text().await;
                match body {
                    Ok(body) => Ok(body),
                    Err(e) => Err(SharesDecodingError::RequestError(e)),
                }
            } else {
                Err(SharesDecodingError::ResponseContent {
                    status: response.status(),
                    message: response.text().await.unwrap_or_default(),
                    url,
                })
            }
        }
        Err(e) => Err(SharesDecodingError::RequestError(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic native-libsodium fixture, generated with crypto_box_seed_keypair
    // from seed bytes 0..31 and crypto_box_seal (the sodiumoxide construction).
    const SECRET: &str = "PZTupJxYCu+BaTV2K+BJVZ1tFEDe3hLmoSXxhB//jm8=";
    const PUBLIC: &str = "RwHQhIhFH1RaQJ+1iuPlhYHKQKw/fxFGmM1x3qxzygE=";
    const CIPHERTEXT: &str = "tYslsdK1fan3ZTcJfhqRpv1McqHvOrkpkyVgxvbHc13vpTUfSy+nCvqcHZl/E8kJu40kKpk6Q5eWeMjpEwDbeFS8zvuJ/r6g4d4CT/shyp3l5R+2F2A/HyjZusSnwQ==";
    const MESSAGE: &[u8] = b"synthetic sodiumoxide-compatible share fixture";

    #[test]
    fn imports_existing_private_key_and_opens_native_sealed_box() {
        let key = SharesEncryptionKeyPair::from_b64_private_key_string(SECRET.into()).unwrap();
        assert_eq!(STANDARD.encode(key.keypair.public_key), PUBLIC);
        assert_eq!(
            key.open_sealed_box(STANDARD.decode(CIPHERTEXT).unwrap())
                .unwrap(),
            MESSAGE
        );
    }

    #[test]
    fn rejects_invalid_private_key_encoding_and_lengths() {
        assert!(matches!(
            SharesEncryptionKeyPair::from_b64_private_key_string("!".into()),
            Err(SharesDecodingError::DecodingError(_))
        ));
        for len in [0, 31, 33, 64] {
            assert!(matches!(
                SharesEncryptionKeyPair::from_b64_private_key_string(STANDARD.encode(vec![1; len])),
                Err(SharesDecodingError::ParsingKeyError)
            ));
        }
    }

    #[test]
    fn rejects_wrong_key_tampering_and_truncated_ciphertexts() {
        let key = SharesEncryptionKeyPair::from_b64_private_key_string(SECRET.into()).unwrap();
        let ciphertext = STANDARD.decode(CIPHERTEXT).unwrap();
        let wrong = SharesEncryptionKeyPair::from_b64_private_key_string(STANDARD.encode([42; 32]))
            .unwrap();
        assert!(matches!(
            wrong.open_sealed_box(ciphertext.clone()),
            Err(SharesDecodingError::SealedBoxOpenError)
        ));
        for i in 0..ciphertext.len() {
            let mut changed = ciphertext.clone();
            changed[i] ^= 1;
            assert!(matches!(
                key.open_sealed_box(changed),
                Err(SharesDecodingError::SealedBoxOpenError)
            ));
            assert!(matches!(
                key.open_sealed_box(ciphertext[..i].to_vec()),
                Err(SharesDecodingError::SealedBoxOpenError)
            ));
        }
    }

    #[test]
    fn explicit_zeroize_clears_hardened_key_and_debug_omits_secret() {
        let mut key = SharesEncryptionKeyPair::from_b64_private_key_string(SECRET.into()).unwrap();
        assert_eq!(
            format!("{key:?}"),
            format!(
                "SharesEncryptionKeyPair {{ pk: {:?}, .. }}",
                key.keypair.public_key
            )
        );
        key.zeroize();
        assert_eq!(key.keypair.public_key, [0; 32]);
        assert_eq!(&key.keypair.private_key[..], &[0; 32]);
    }

    #[tokio::test]
    async fn tasks_share_hardened_storage_until_the_last_owner_drops() {
        use std::sync::Arc;
        use tokio::sync::oneshot;

        let keys = Arc::new(
            SharesEncryptionKeyPairs::from_b64_private_key_strings(SECRET.into(), String::new())
                .unwrap(),
        );
        let weak = Arc::downgrade(&keys);
        let storage = keys.current_key_pair.keypair.private_key.as_ptr() as usize;
        let worker_keys = Arc::clone(&keys);
        let (start, wait) = oneshot::channel();
        let task = tokio::spawn(async move {
            wait.await.unwrap();
            assert_eq!(
                worker_keys.current_key_pair.keypair.private_key.as_ptr() as usize,
                storage
            );
            worker_keys
                .current_key_pair
                .open_sealed_box(STANDARD.decode(CIPHERTEXT).unwrap())
                .unwrap()
        });
        assert_eq!(Arc::strong_count(&keys), 2);
        drop(keys);
        assert!(weak.upgrade().is_some());
        start.send(()).unwrap();
        assert_eq!(task.await.unwrap(), MESSAGE);
        // The final task owner releases the key set; Drop clears its private buffers.
        assert!(weak.upgrade().is_none());
    }

    #[tokio::test]
    async fn cancelling_a_task_releases_its_key_ownership() {
        use std::sync::Arc;
        use tokio::sync::oneshot;

        let keys = Arc::new(
            SharesEncryptionKeyPairs::from_b64_private_key_strings(SECRET.into(), String::new())
                .unwrap(),
        );
        let weak = Arc::downgrade(&keys);
        let worker_keys = Arc::clone(&keys);
        let (ready, started) = oneshot::channel();
        let task = tokio::spawn(async move {
            ready.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(worker_keys);
        });
        started.await.unwrap();
        drop(keys);
        assert!(weak.upgrade().is_some());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn empty_plaintext_round_trips() {
        let key = SharesEncryptionKeyPair::from_b64_private_key_string(SECRET.into()).unwrap();
        let mut ciphertext = vec![0; sealedbox::OVERHEAD_LENGTH];
        sealedbox::encrypt(b"", &key.keypair.public_key, &mut ciphertext).unwrap();
        assert_eq!(key.open_sealed_box(ciphertext).unwrap(), b"");
    }

    #[test]
    fn quantum_box_seed_round_trips_and_rejects_invalid_inputs() {
        let seed_b64 = STANDARD.encode([7u8; QUANTUM_BOX_SEED_LENGTH]);
        let key = QuantumBoxKeyPair::from_b64_seed_string(seed_b64).unwrap();
        let pk = key.public_key().unwrap();

        let ciphertext = quantum_box::PublicKey::seal(&pk, MESSAGE, None).unwrap();
        assert_eq!(key.open_quantum_box(&ciphertext).unwrap(), MESSAGE);

        // Empty plaintext round-trip.
        let empty_ct = quantum_box::PublicKey::seal(&pk, b"", None).unwrap();
        assert_eq!(key.open_quantum_box(&empty_ct).unwrap(), b"");

        // Wrong key, tampered ciphertext, and truncated ciphertext fail.
        let wrong = QuantumBoxKeyPair::from_b64_seed_string(STANDARD.encode([9u8; 32])).unwrap();
        assert!(matches!(
            wrong.open_quantum_box(&ciphertext),
            Err(SharesDecodingError::QuantumBoxOpenError)
        ));
        let mut tampered = ciphertext.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        assert!(matches!(
            key.open_quantum_box(&tampered),
            Err(SharesDecodingError::QuantumBoxOpenError)
        ));
        assert!(matches!(
            key.open_quantum_box(&ciphertext[..10]),
            Err(SharesDecodingError::QuantumBoxOpenError)
        ));

        // Invalid base64 and wrong seed lengths fail.
        assert!(matches!(
            QuantumBoxKeyPair::from_b64_seed_string("!".into()),
            Err(SharesDecodingError::DecodingError(_))
        ));
        for len in [0, 31, 33, 64] {
            assert!(matches!(
                QuantumBoxKeyPair::from_b64_seed_string(STANDARD.encode(vec![1u8; len])),
                Err(SharesDecodingError::ParsingKeyError)
            ));
        }
    }

    #[test]
    fn quantum_box_explicit_zeroize_clears_key_and_debug_omits_secret() {
        let seed_b64 = STANDARD.encode([11u8; QUANTUM_BOX_SEED_LENGTH]);
        let mut key = QuantumBoxKeyPair::from_b64_seed_string(seed_b64).unwrap();
        let pk = key.public_key().unwrap();
        let ciphertext = quantum_box::PublicKey::seal(&pk, MESSAGE, None).unwrap();

        assert_eq!(
            format!("{key:?}"),
            "QuantumBoxKeyPair { configured: true, .. }"
        );
        key.zeroize();
        assert_eq!(
            format!("{key:?}"),
            "QuantumBoxKeyPair { configured: false, .. }"
        );
        assert!(matches!(
            key.open_quantum_box(&ciphertext),
            Err(SharesDecodingError::QuantumBoxOpenError)
        ));
    }

    fn mock_secrets_manager_client(endpoint_url: &str, region: &str) -> SecretsManagerClient {
        use aws_credential_types::Credentials;
        let conf = aws_sdk_secretsmanager::Config::builder()
            .behavior_version(aws_sdk_secretsmanager::config::BehaviorVersion::latest())
            .region(aws_sdk_secretsmanager::config::Region::new(
                region.to_string(),
            ))
            .endpoint_url(endpoint_url)
            .credentials_provider(Credentials::new("test", "test", None, None, "test"))
            .build();
        SecretsManagerClient::from_conf(conf)
    }

    async fn mount_secret_response(
        server: &wiremock::MockServer,
        secret_id: &str,
        version_stage: &str,
        response: wiremock::ResponseTemplate,
    ) {
        use wiremock::matchers::{body_partial_json, header, method};
        use wiremock::Mock;

        Mock::given(method("POST"))
            .and(header("x-amz-target", "secretsmanager.GetSecretValue"))
            .and(body_partial_json(serde_json::json!({
                "SecretId": secret_id,
                "VersionStage": version_stage,
            })))
            .respond_with(response)
            .mount(server)
            .await;
    }

    fn secret_ok_response(secret_string: &str) -> wiremock::ResponseTemplate {
        wiremock::ResponseTemplate::new(200)
            .insert_header("content-type", "application/x-amz-json-1.1")
            .set_body_json(serde_json::json!({ "SecretString": secret_string }))
    }

    fn secret_error_response(error_type: &str, message: &str) -> wiremock::ResponseTemplate {
        wiremock::ResponseTemplate::new(400)
            .insert_header("content-type", "application/x-amz-json-1.1")
            .set_body_json(serde_json::json!({
                "__type": error_type,
                "Message": message,
            }))
    }

    #[tokio::test]
    async fn from_storage_loads_ecdh_and_quantum_box_from_separate_clients() {
        let ecdh_server = wiremock::MockServer::start().await;
        let qb_server = wiremock::MockServer::start().await;

        let ecdh_prev = STANDARD.encode([2u8; 32]);
        let qb_curr = STANDARD.encode([3u8; 32]);
        let qb_prev = STANDARD.encode([4u8; 32]);

        mount_secret_response(
            &ecdh_server,
            "stage/iris-mpc/ecdh-private-key-1",
            CURRENT_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &ecdh_server,
            "stage/iris-mpc/ecdh-private-key-1",
            PREVIOUS_SECRET_LABEL,
            secret_ok_response(&ecdh_prev),
        )
        .await;
        mount_secret_response(
            &qb_server,
            "stage/iris-mpc/quantum-box-private-key-1",
            CURRENT_SECRET_LABEL,
            secret_ok_response(&qb_curr),
        )
        .await;
        mount_secret_response(
            &qb_server,
            "stage/iris-mpc/quantum-box-private-key-1",
            PREVIOUS_SECRET_LABEL,
            secret_ok_response(&qb_prev),
        )
        .await;

        let ecdh_client = mock_secrets_manager_client(&ecdh_server.uri(), "eu-north-1");
        let qb_client = mock_secrets_manager_client(&qb_server.uri(), "eu-central-1");

        let keys = SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            ecdh_client,
            qb_client,
            "stage",
            &1,
            true,
        )
        .await
        .unwrap();

        assert!(keys.previous_key_pair.is_some());
        let qb_keys = keys.quantum_box_key_pairs.as_ref().unwrap();
        assert!(qb_keys.previous_key_pair.is_some());

        let curr_ct = quantum_box::PublicKey::seal(
            &qb_keys.current_key_pair.public_key().unwrap(),
            MESSAGE,
            None,
        )
        .unwrap();
        assert_eq!(
            qb_keys.current_key_pair.open_quantum_box(&curr_ct).unwrap(),
            MESSAGE
        );

        let prev_pk = qb_keys
            .previous_key_pair
            .as_ref()
            .unwrap()
            .public_key()
            .unwrap();
        let prev_ct = quantum_box::PublicKey::seal(&prev_pk, MESSAGE, None).unwrap();
        assert_eq!(
            qb_keys
                .previous_key_pair
                .as_ref()
                .unwrap()
                .open_quantum_box(&prev_ct)
                .unwrap(),
            MESSAGE
        );
    }

    #[tokio::test]
    async fn from_storage_allows_missing_previous_quantum_box_version() {
        let server = wiremock::MockServer::start().await;
        let qb_curr = STANDARD.encode([5u8; 32]);

        mount_secret_response(
            &server,
            "stage/iris-mpc/ecdh-private-key-0",
            CURRENT_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "stage/iris-mpc/ecdh-private-key-0",
            PREVIOUS_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "stage/iris-mpc/quantum-box-private-key-0",
            CURRENT_SECRET_LABEL,
            secret_ok_response(&qb_curr),
        )
        .await;
        mount_secret_response(
            &server,
            "stage/iris-mpc/quantum-box-private-key-0",
            PREVIOUS_SECRET_LABEL,
            secret_error_response("ResourceNotFoundException", "AWSPREVIOUS not found"),
        )
        .await;

        let client = mock_secrets_manager_client(&server.uri(), "eu-central-1");
        let keys = SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            client.clone(),
            client,
            "stage",
            &0,
            true,
        )
        .await
        .unwrap();

        let qb_keys = keys.quantum_box_key_pairs.as_ref().unwrap();
        assert!(qb_keys.previous_key_pair.is_none());
    }

    #[tokio::test]
    async fn from_storage_handles_missing_quantum_box_secret_based_on_required_flag() {
        let server = wiremock::MockServer::start().await;

        mount_secret_response(
            &server,
            "dev/iris-mpc/ecdh-private-key-2",
            CURRENT_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "dev/iris-mpc/ecdh-private-key-2",
            PREVIOUS_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "dev/iris-mpc/quantum-box-private-key-2",
            CURRENT_SECRET_LABEL,
            secret_error_response("ResourceNotFoundException", "Secret not found"),
        )
        .await;

        let client = mock_secrets_manager_client(&server.uri(), "us-east-1");

        // Optional mode falls back to legacy ECDH only.
        let optional = SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            client.clone(),
            client.clone(),
            "dev",
            &2,
            false,
        )
        .await
        .unwrap();
        assert!(optional.quantum_box_key_pairs.is_none());

        // Required mode fails loudly.
        let required = SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            client.clone(),
            client,
            "dev",
            &2,
            true,
        )
        .await;
        assert!(matches!(
            required,
            Err(SharesDecodingError::SecretsManagerError(_))
        ));
    }

    #[tokio::test]
    async fn from_storage_does_not_swallow_non_not_found_quantum_box_errors() {
        let server = wiremock::MockServer::start().await;

        mount_secret_response(
            &server,
            "stage/iris-mpc/ecdh-private-key-0",
            CURRENT_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "stage/iris-mpc/ecdh-private-key-0",
            PREVIOUS_SECRET_LABEL,
            secret_ok_response(SECRET),
        )
        .await;
        mount_secret_response(
            &server,
            "stage/iris-mpc/quantum-box-private-key-0",
            CURRENT_SECRET_LABEL,
            secret_error_response("AccessDeniedException", "Access denied"),
        )
        .await;

        let client = mock_secrets_manager_client(&server.uri(), "eu-central-1");
        let result = SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            client.clone(),
            client,
            "stage",
            &0,
            false,
        )
        .await;
        assert!(matches!(
            result,
            Err(SharesDecodingError::SecretsManagerError(_))
        ));
    }
}
