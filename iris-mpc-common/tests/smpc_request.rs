mod tests {
    use alkali::asymmetric::seal::curve25519xsalsa20poly1305 as sealedbox;
    use aws_credential_types::{provider::SharedCredentialsProvider, Credentials};
    use aws_sdk_s3::Client as S3Client;
    use base64::{engine::general_purpose::STANDARD, Engine};
    use iris_mpc_common::helpers::{
        key_pair::{QuantumBoxKeyPairs, SharesDecodingError, SharesEncryptionKeyPairs},
        sha256::sha256_as_hex_string,
        smpc_request::{
            decrypt_iris_share, get_iris_data_by_party_id, validate_iris_share, IrisCodeSharesJSON,
            ReAuthRequest, UniquenessRequest,
        },
    };
    use serde_json::json;
    use std::sync::Arc;
    use wiremock::{
        matchers::{header_regex, method},
        Mock, MockServer, ResponseTemplate,
    };

    const IRIS_SHARE_QUANTUM_BOX_INFO: Option<&[u8]> = Some(b"worldcoin/iris-share/v1");

    const PREVIOUS_PUBLIC_KEY: &str = "1UY8lKlS7aVj5ZnorSfLIHlG3jg+L4ToVi4K+mLKqFQ=";
    const PREVIOUS_PRIVATE_KEY: &str = "X26wWfzP5fKMP7QMz0X3eZsEeF4NhJU92jT69wZg6x8=";

    const CURRENT_PUBLIC_KEY: &str = "HDp962tQyZIG9t+GX4JM0i1wgJx/YGpHGsuDSD34KBA=";
    const CURRENT_PRIVATE_KEY: &str = "14Z6Zijg3kbFN//R9BRKLeTS/wCiZMfK6AurEr/nAZg=";

    fn seal(message: &[u8], public_key: &sealedbox::PublicKey) -> Vec<u8> {
        let mut ciphertext = vec![0; message.len() + sealedbox::OVERHEAD_LENGTH];
        sealedbox::encrypt(message, public_key, &mut ciphertext).unwrap();
        ciphertext
    }

    fn get_key_pairs(
        current_sk_string: String,
        previous_sk_string: String,
    ) -> SharesEncryptionKeyPairs {
        SharesEncryptionKeyPairs::from_b64_private_key_strings(
            current_sk_string,
            previous_sk_string,
        )
        .unwrap()
    }

    fn mock_iris_code_shares_json() -> IrisCodeSharesJSON {
        IrisCodeSharesJSON {
            iris_version: "1.0".to_string(),
            iris_shares_version: "1.3".to_string(),
            left_iris_code_shares: STANDARD.encode("left_iris_code_mock"),
            right_iris_code_shares: STANDARD.encode("right_iris_code_mock"),
            left_mask_code_shares: STANDARD.encode("left_iris_mask_mock"),
            right_mask_code_shares: STANDARD.encode("right_iris_mask_mock"),
        }
    }

    #[test]
    fn test_reauth_request_accepts_snake_case_skip_persistence() {
        let request: ReAuthRequest = serde_json::from_value(json!({
            "reauth_id": "test-reauth-id",
            "s3_key": "test-s3-key",
            "serial_id": 42,
            "skip_persistence": true,
            "use_or_rule": false,
        }))
        .unwrap();

        assert_eq!(request.skip_persistence, Some(true));
    }

    #[tokio::test]
    async fn test_retrieve_iris_shares_from_s3_success() {
        let mock_server = MockServer::start().await;
        let bucket_name = "bobTheBucket";
        let key = "kateTheKey";
        let response_body = json!({
            "iris_share_0": "share_0_data",
            "iris_share_1": "share_1_data",
            "iris_share_2": "share_2_data",
            "iris_hashes_0": "hash_0",
            "iris_hashes_1": "hash_1",
            "iris_hashes_2": "hash_2"
        });

        let data = response_body.to_string();

        Mock::given(method("GET"))
            .and(header_regex(
                "authorization",
                r"^AWS4-HMAC-SHA256 Credential=test-access-key/[0-9]{8}/us-west-2/s3/aws4_request,",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("Content-Type", "application/octet-stream")
                    .set_body_raw(data, "application/octet-stream"),
            )
            .mount(&mock_server)
            .await;

        let credentials =
            Credentials::new("test-access-key", "test-secret-key", None, None, "test");
        let credentials_provider = SharedCredentialsProvider::new(credentials);
        // Configure the S3Client to point to the mock server
        let config = aws_config::from_env()
            .region("us-west-2")
            .endpoint_url(mock_server.uri())
            .credentials_provider(credentials_provider)
            .load()
            .await;
        let s3_config = aws_sdk_s3::config::Builder::from(&config)
            .endpoint_url(mock_server.uri())
            .force_path_style(true)
            .build();

        let s3_client = Arc::new(S3Client::from_conf(s3_config));

        let smpc_request = UniquenessRequest {
            signup_id: "test_signup_id".to_string(),
            s3_key: key.to_string(),
            or_rule_serial_ids: None,
            skip_persistence: None,
            full_face_mirror_attacks_detection_enabled: Some(true),
            disable_anonymized_stats: None,
        };

        let result = get_iris_data_by_party_id(
            smpc_request.s3_key.as_str(),
            0,
            &bucket_name.to_string(),
            &s3_client,
        )
        .await;

        assert!(result.is_ok());
        let (share, hash) = result.unwrap();
        assert_eq!(share, "share_0_data".to_string());
        assert_eq!(hash, "hash_0".to_string());
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_success() {
        // Mocked base64 encoded JSON string
        let iris_codes_json = IrisCodeSharesJSON {
            iris_version: "1.0".to_string(),
            iris_shares_version: "1.3".to_string(),
            left_iris_code_shares: "left_code".to_string(),
            right_iris_code_shares: "right_code".to_string(),
            left_mask_code_shares: "left_mask".to_string(),
            right_mask_code_shares: "right_mask".to_string(),
        };

        let decoded_public_key = STANDARD.decode(CURRENT_PUBLIC_KEY.as_bytes()).unwrap();
        let shares_encryption_public_key =
            sealedbox::PublicKey::try_from(decoded_public_key.as_slice()).unwrap();

        // convert iris code to JSON string, sealbox and encode as BASE64
        let json_string = serde_json::to_string(&iris_codes_json).unwrap();
        let sealed_box = seal(json_string.as_bytes(), &shares_encryption_public_key);
        let encoded_share = STANDARD.encode(sealed_box);

        // A current-key success must not depend on a fallback key being present.
        let key_pair = get_key_pairs(CURRENT_PRIVATE_KEY.to_string(), String::new());

        let result = decrypt_iris_share(encoded_share, &key_pair);

        assert!(result.is_ok());
        assert_eq!(result.unwrap(), iris_codes_json);
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_using_previous_valid_key() {
        // Mocked base64 encoded JSON string
        let iris_code_shares_json = mock_iris_code_shares_json();

        // Use previous public key to encrypt the shares
        let decoded_public_key = STANDARD.decode(PREVIOUS_PUBLIC_KEY.as_bytes()).unwrap();
        let shares_encryption_public_key =
            sealedbox::PublicKey::try_from(decoded_public_key.as_slice()).unwrap();

        // convert iris code to JSON string, sealbox and encode as BASE64
        let json_string = serde_json::to_string(&iris_code_shares_json).unwrap();
        let sealed_box = seal(json_string.as_bytes(), &shares_encryption_public_key);
        let encoded_share = STANDARD.encode(sealed_box);

        let key_pair = get_key_pairs(
            CURRENT_PRIVATE_KEY.to_string(),
            PREVIOUS_PRIVATE_KEY.to_string(),
        );

        assert!(matches!(
            key_pair
                .current_key_pair
                .open_sealed_box(STANDARD.decode(&encoded_share).unwrap())
                .map_err(SharesDecodingError::from),
            Err(SharesDecodingError::SealedBoxOpenError)
        ));

        // Decrypt the share. It will succeed, by first attempting to use the current
        // private key (failing), and then the previous private key (succeeding)
        let result = decrypt_iris_share(encoded_share, &key_pair);

        assert!(result.is_ok());
        assert_eq!(result.unwrap(), iris_code_shares_json);
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_non_existent_previous_private_key() {
        // Mocked base64 encoded JSON string
        let iris_code_shares_json = mock_iris_code_shares_json();

        // Use previous public key to encrypt the shares
        let decoded_public_key = STANDARD.decode(PREVIOUS_PUBLIC_KEY.as_bytes()).unwrap();
        let shares_encryption_public_key =
            sealedbox::PublicKey::try_from(decoded_public_key.as_slice()).unwrap();
        let json_string = serde_json::to_string(&iris_code_shares_json).unwrap();
        let sealed_box = seal(json_string.as_bytes(), &shares_encryption_public_key);
        let encoded_share = STANDARD.encode(&sealed_box);

        // Set the previous key to be empty
        let key_pair = get_key_pairs(CURRENT_PRIVATE_KEY.to_string(), "".to_string());

        // Decrypt the share. It will fail: it will attempt to decrypt using the current
        // key, but the share was encrypted using the previous key. The previous
        // key does not exist, so it will return a sealed box open error
        let result = decrypt_iris_share(encoded_share, &key_pair);
        assert!(matches!(
            result,
            Err(SharesDecodingError::SealedBoxOpenError)
        ));
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_invalid_base64() {
        let invalid_base64 = "InvalidBase64String";
        let key_pair = get_key_pairs(
            CURRENT_PRIVATE_KEY.to_string(),
            CURRENT_PRIVATE_KEY.to_string(),
        );

        let result = decrypt_iris_share(invalid_base64.to_string(), &key_pair);

        assert!(matches!(
            result,
            Err(SharesDecodingError::Base64DecodeError)
        ));
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_invalid_utf8() {
        let invalid_utf8 = vec![0, 159, 146, 150]; // Not valid UTF-8

        let decoded_public_key = STANDARD.decode(CURRENT_PUBLIC_KEY.as_bytes()).unwrap();
        let shares_encryption_public_key =
            sealedbox::PublicKey::try_from(decoded_public_key.as_slice()).unwrap();
        let sealed_box = seal(&invalid_utf8, &shares_encryption_public_key);
        let encoded_share = STANDARD.encode(&sealed_box);

        let key_pair = get_key_pairs(
            PREVIOUS_PRIVATE_KEY.to_string(),
            CURRENT_PRIVATE_KEY.to_string(),
        );

        let result = decrypt_iris_share(encoded_share, &key_pair);

        assert!(matches!(
            result,
            Err(SharesDecodingError::DecodedShareParsingToUTF8Error(_))
        ));
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_invalid_json() {
        let invalid_json = "totally-not-a-json-string";

        let decoded_public_key = STANDARD.decode(CURRENT_PUBLIC_KEY.as_bytes()).unwrap();
        let shares_encryption_public_key =
            sealedbox::PublicKey::try_from(decoded_public_key.as_slice()).unwrap();
        let sealed_box = seal(invalid_json.as_bytes(), &shares_encryption_public_key);
        let encoded_share = STANDARD.encode(&sealed_box);

        let key_pair = get_key_pairs(
            PREVIOUS_PRIVATE_KEY.to_string(),
            CURRENT_PRIVATE_KEY.to_string(),
        );

        let result = decrypt_iris_share(encoded_share, &key_pair);

        assert!(matches!(result, Err(SharesDecodingError::SerdeError(_))));
    }

    fn dual_key_pairs(
        qb_current_seed: [u8; 32],
        qb_previous_seed: Option<[u8; 32]>,
    ) -> (
        SharesEncryptionKeyPairs,
        quantum_box::PublicKey,
        Option<quantum_box::PublicKey>,
    ) {
        let qb_keys = QuantumBoxKeyPairs::from_b64_seed_strings(
            STANDARD.encode(qb_current_seed),
            qb_previous_seed.map(|s| STANDARD.encode(s)),
        )
        .unwrap();
        let qb_current_pk = qb_keys.current_key_pair.public_key().unwrap();
        let qb_previous_pk = qb_keys
            .previous_key_pair
            .as_ref()
            .map(|k| k.public_key().unwrap());
        let key_pairs = get_key_pairs(
            CURRENT_PRIVATE_KEY.to_string(),
            PREVIOUS_PRIVATE_KEY.to_string(),
        )
        .with_quantum_box_key_pairs(Some(qb_keys));
        (key_pairs, qb_current_pk, qb_previous_pk)
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_quantum_box_current_and_previous_alongside_legacy() {
        let iris_code_shares_json = mock_iris_code_shares_json();
        let json_string = serde_json::to_string(&iris_code_shares_json).unwrap();
        let (key_pairs, qb_current_pk, qb_previous_pk) =
            dual_key_pairs([0x11; 32], Some([0x22; 32]));

        // 1. Quantum Box current key.
        let qb_current_ct = quantum_box::PublicKey::seal(
            &qb_current_pk,
            json_string.as_bytes(),
            IRIS_SHARE_QUANTUM_BOX_INFO,
        )
        .unwrap();
        assert_eq!(
            decrypt_iris_share(STANDARD.encode(qb_current_ct), &key_pairs).unwrap(),
            iris_code_shares_json
        );

        // 2. Quantum Box previous key.
        let qb_previous_ct = quantum_box::PublicKey::seal(
            qb_previous_pk.as_ref().unwrap(),
            json_string.as_bytes(),
            IRIS_SHARE_QUANTUM_BOX_INFO,
        )
        .unwrap();
        assert_eq!(
            decrypt_iris_share(STANDARD.encode(qb_previous_ct), &key_pairs).unwrap(),
            iris_code_shares_json
        );

        // 3. Legacy ECDH current key still works with Quantum Box keys loaded.
        let ecdh_current_pk = sealedbox::PublicKey::try_from(
            STANDARD
                .decode(CURRENT_PUBLIC_KEY.as_bytes())
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        let ecdh_current_ct = seal(json_string.as_bytes(), &ecdh_current_pk);
        assert_eq!(
            decrypt_iris_share(STANDARD.encode(ecdh_current_ct), &key_pairs).unwrap(),
            iris_code_shares_json
        );

        // 4. Legacy ECDH previous key still works with Quantum Box keys loaded.
        let ecdh_previous_pk = sealedbox::PublicKey::try_from(
            STANDARD
                .decode(PREVIOUS_PUBLIC_KEY.as_bytes())
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        let ecdh_previous_ct = seal(json_string.as_bytes(), &ecdh_previous_pk);
        assert_eq!(
            decrypt_iris_share(STANDARD.encode(ecdh_previous_ct), &key_pairs).unwrap(),
            iris_code_shares_json
        );
    }

    #[tokio::test]
    async fn test_decrypt_iris_share_quantum_box_error_cases() {
        let iris_code_shares_json = mock_iris_code_shares_json();
        let json_string = serde_json::to_string(&iris_code_shares_json).unwrap();
        let (key_pairs, qb_current_pk, _) = dual_key_pairs([0x33; 32], None);

        // Wrong Quantum Box key -> QuantumBoxOpenError.
        let unrelated_pk = quantum_box::SecretKey::from_seed(&[0x99; 32]).public_key();
        let wrong_qb_ct = quantum_box::PublicKey::seal(
            &unrelated_pk,
            json_string.as_bytes(),
            IRIS_SHARE_QUANTUM_BOX_INFO,
        )
        .unwrap();
        assert!(matches!(
            decrypt_iris_share(STANDARD.encode(&wrong_qb_ct), &key_pairs),
            Err(SharesDecodingError::QuantumBoxOpenError)
        ));

        for wrong_info in [None, Some(b"worldcoin/iris-share/v2".as_slice())] {
            let ct =
                quantum_box::PublicKey::seal(&qb_current_pk, json_string.as_bytes(), wrong_info)
                    .unwrap();
            assert!(matches!(
                decrypt_iris_share(STANDARD.encode(ct), &key_pairs),
                Err(SharesDecodingError::QuantumBoxOpenError)
            ));
        }

        // Legacy ciphertext sealed with wrong ECDH key -> still SealedBoxOpenError.
        let unrelated_ecdh_pk = sealedbox::Keypair::generate().unwrap().public_key;
        let wrong_ecdh_ct = seal(json_string.as_bytes(), &unrelated_ecdh_pk);
        assert!(matches!(
            decrypt_iris_share(STANDARD.encode(wrong_ecdh_ct), &key_pairs),
            Err(SharesDecodingError::SealedBoxOpenError)
        ));

        // Quantum Box ciphertext when no Quantum Box keys are loaded -> SealedBoxOpenError.
        let legacy_only = get_key_pairs(
            CURRENT_PRIVATE_KEY.to_string(),
            PREVIOUS_PRIVATE_KEY.to_string(),
        );
        let qb_ct = quantum_box::PublicKey::seal(
            &qb_current_pk,
            json_string.as_bytes(),
            IRIS_SHARE_QUANTUM_BOX_INFO,
        )
        .unwrap();
        assert!(matches!(
            decrypt_iris_share(STANDARD.encode(qb_ct), &legacy_only),
            Err(SharesDecodingError::SealedBoxOpenError)
        ));

        // Invalid UTF-8 inside valid Quantum Box ciphertext.
        let invalid_utf8 = vec![0, 159, 146, 150];
        let invalid_utf8_ct = quantum_box::PublicKey::seal(
            &qb_current_pk,
            &invalid_utf8,
            IRIS_SHARE_QUANTUM_BOX_INFO,
        )
        .unwrap();
        assert!(matches!(
            decrypt_iris_share(STANDARD.encode(invalid_utf8_ct), &key_pairs),
            Err(SharesDecodingError::DecodedShareParsingToUTF8Error(_))
        ));

        // Invalid JSON inside valid Quantum Box ciphertext.
        let invalid_json_ct =
            quantum_box::PublicKey::seal(&qb_current_pk, b"not-json", IRIS_SHARE_QUANTUM_BOX_INFO)
                .unwrap();
        assert!(matches!(
            decrypt_iris_share(STANDARD.encode(invalid_json_ct), &key_pairs),
            Err(SharesDecodingError::SerdeError(_))
        ));
    }

    #[tokio::test]
    async fn test_validate_iris_share() {
        let mock_iris_code_shares_json = mock_iris_code_shares_json();
        let mock_serialized_iris = serde_json::to_string(&mock_iris_code_shares_json).unwrap();
        let mock_hash = sha256_as_hex_string(mock_serialized_iris.into_bytes());

        let is_valid = validate_iris_share(mock_hash, mock_iris_code_shares_json).unwrap();

        assert!(is_valid, "The iris share should be valid");
    }

    #[tokio::test]
    async fn test_validate_iris_share_invalid() {
        // Arrange
        let mock_iris_code_shares_json = mock_iris_code_shares_json();
        let incorrect_hash = "incorrect_hash_value".to_string();

        // Act
        let is_valid = validate_iris_share(incorrect_hash, mock_iris_code_shares_json).unwrap();

        // Assert
        assert!(!is_valid, "The iris share should be invalid");
    }

    #[cfg(all(test, feature = "explicit-sns-batching"))]
    mod compressed_batch_tests {
        use iris_mpc_common::helpers::smpc_request::{
            CompactBatchRequest, CompressedBatchPayload, IdentityDeletionRequest, RequestPayload,
            UniquenessRequest, IDENTITY_DELETION_MESSAGE_TYPE, UNIQUENESS_MESSAGE_TYPE,
        };

        #[test]
        fn test_compact_batch_compression_round_trip() {
            // Create a batch with multiple item types
            let items = vec![
                RequestPayload::Uniqueness(UniquenessRequest {
                    signup_id: "user123".to_string(),
                    s3_key: "path/to/data".to_string(),
                    or_rule_serial_ids: None,
                    skip_persistence: None,
                    full_face_mirror_attacks_detection_enabled: Some(true),
                    disable_anonymized_stats: None,
                }),
                RequestPayload::IdentityDeletion(IdentityDeletionRequest { serial_id: 42 }),
            ];

            let batch = CompactBatchRequest { items };

            // Compress
            let compressed = batch.compress().expect("compression should succeed");

            // Wrap in payload (as it would be sent over the wire)
            let payload = CompressedBatchPayload { data: compressed };
            let wire_json = serde_json::to_string(&payload).unwrap();

            // Deserialize from wire format
            let parsed_payload: CompressedBatchPayload = serde_json::from_str(&wire_json).unwrap();

            // Decompress
            let decompressed = CompactBatchRequest::decompress(&parsed_payload.data)
                .expect("decompression should succeed");

            // Verify
            assert_eq!(decompressed.items.len(), 2);

            assert_eq!(
                decompressed.items[0].message_type(),
                UNIQUENESS_MESSAGE_TYPE
            );

            assert_eq!(
                decompressed.items[1].message_type(),
                IDENTITY_DELETION_MESSAGE_TYPE
            );

            // Verify into_sqs_message conversion works
            let sqs_msg = decompressed.items[0]
                .clone()
                .into_sqs_message("req-001".to_string())
                .unwrap();
            assert_eq!(sqs_msg.message_id, "req-001");
            let msg_type_attr = sqs_msg.message_attributes.get("message_type").unwrap();
            assert_eq!(msg_type_attr.string_value(), Some(UNIQUENESS_MESSAGE_TYPE));
        }

        #[test]
        fn test_compression_size_reduction() {
            // Create a batch of 100 uniqueness requests
            let items: Vec<RequestPayload> = (0..100)
                .map(|i| {
                    RequestPayload::Uniqueness(UniquenessRequest {
                        signup_id: format!("user-{}", i),
                        s3_key: format!("path/to/data/{}", i),
                        or_rule_serial_ids: None,
                        skip_persistence: None,
                        full_face_mirror_attacks_detection_enabled: Some(true),
                        disable_anonymized_stats: None,
                    })
                })
                .collect();

            let batch = CompactBatchRequest { items };

            // Get uncompressed JSON size
            let json = serde_json::to_string(&batch).unwrap();
            let json_size = json.len();

            // Get compressed size
            let compressed = batch.compress().unwrap();
            let compressed_size = compressed.len();

            println!("JSON size: {} bytes", json_size);
            println!("Compressed size: {} bytes", compressed_size);
            println!(
                "Compression ratio: {:.1}%",
                (compressed_size as f64 / json_size as f64) * 100.0
            );

            // Compressed should be significantly smaller
            assert!(
                compressed_size < json_size / 2,
                "Compression should achieve at least 50% reduction"
            );
        }
    }
}
