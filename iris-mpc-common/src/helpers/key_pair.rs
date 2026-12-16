use alkali::AlkaliError;
use aws_sdk_secretsmanager::{error::SdkError, operation::get_secret_value::GetSecretValueError};
use std::{string::FromUtf8Error, time::Duration};
use thiserror::Error;

pub use ampc_server_utils::decryption::{
    DecryptedShare, DecryptionScheme, KeyStage, QuantumBoxKeyPair, QuantumBoxKeyPairs,
    QuantumBoxOpenOutcome, SharesEncryptionKeyPair, SharesEncryptionKeyPairs,
    DEFAULT_KEY_LOAD_TIMEOUT,
};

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
    #[error("Secret rotated concurrently during load")]
    SecretRotationInProgress,
    #[error("Timed out loading keys from Secrets Manager after {0:?}")]
    KeyLoadTimeout(Duration),
    #[error("Public key not found error")]
    PreviousKeyNotFound,
    #[error("Previous key not found error")]
    PublicKeyNotFound,
    #[error("Private key not found error")]
    PrivateKeyNotFound,
    #[error("Base64 decoding error")]
    Base64DecodeError,
    #[error("hash mismatch")]
    HashMismatch,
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

impl From<ampc_server_utils::decryption::SharesDecodingError> for SharesDecodingError {
    fn from(value: ampc_server_utils::decryption::SharesDecodingError) -> Self {
        use ampc_server_utils::decryption::SharesDecodingError as SharedError;
        match value {
            SharedError::SecretsManagerError(e) => Self::SecretsManagerError(e),
            SharedError::SecretStringNotFound => Self::SecretStringNotFound,
            SharedError::DecodingError(e) => Self::DecodingError(e),
            SharedError::DecodedShareParsingToUTF8Error(e) => {
                Self::DecodedShareParsingToUTF8Error(e)
            }
            SharedError::ParsingKeyError | SharedError::ShareParsingError(_) => {
                Self::ParsingKeyError
            }
            SharedError::SealedBoxOpenError | SharedError::PreviousKeyNotFound => {
                Self::SealedBoxOpenError
            }
            SharedError::QuantumBoxOpenError => Self::QuantumBoxOpenError,
            SharedError::SecretRotationInProgress => Self::SecretRotationInProgress,
            SharedError::KeyLoadTimeout(timeout) => Self::KeyLoadTimeout(timeout),
            SharedError::CryptoError(e) => Self::CryptoError(e),
            SharedError::PrivateKeyNotFound => Self::PrivateKeyNotFound,
            SharedError::Base64DecodeError => Self::Base64DecodeError,
            SharedError::SerdeError(e) => Self::SerdeError(e),
        }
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
