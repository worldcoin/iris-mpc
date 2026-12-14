use aws_sdk_s3::{
    config::{Credentials, Region},
    Client, Config,
};
use axum::{routing::get, Json, Router};
use base64::{engine::general_purpose::STANDARD, Engine};
use iris_mpc::{
    client::iris_data::generate_party_shares, services::processors::get_iris_shares_parse_task,
};
use iris_mpc_common::helpers::key_pair::SharesEncryptionKeyPairs;
use iris_mpc_utils::aws::create_iris_code_shares_s3;
use rand::{rngs::StdRng, SeedableRng};
use std::sync::Arc;
use tokio::{net::TcpListener, sync::Semaphore};

#[test]
fn parse_task_rejects_mismatched_iris_share_hash() -> eyre::Result<()> {
    // Both eyes and their mirrored shares are held on the stack in debug builds.
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()?
        .block_on(check_share_hashes())
}

async fn check_share_hashes() -> eyre::Result<()> {
    let keys = Arc::new(SharesEncryptionKeyPairs::from_b64_private_key_strings(
        STANDARD.encode([1u8; 32]),
        String::new(),
    )?);
    let shares = generate_party_shares(StdRng::seed_from_u64(42));
    let valid = create_iris_code_shares_s3(&shares, &[*keys.current_key_pair.public_key(); 3])?;
    let mut invalid = valid.clone();
    invalid.iris_hashes_1 = "00".repeat(32);

    let app = Router::new()
        .route("/shares/valid", get(move || async move { Json(valid) }))
        .route("/shares/invalid", get(move || async move { Json(invalid) }));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let s3 = Client::from_conf(
        Config::builder()
            .behavior_version_latest()
            .region(Region::new("us-east-1"))
            .credentials_provider(Credentials::new("test", "test", None, None, "test"))
            .endpoint_url(format!("http://{}", listener.local_addr()?))
            .force_path_style(true)
            .build(),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let parse = |key: &str| {
        get_iris_shares_parse_task(
            1,
            keys.clone(),
            Arc::new(Semaphore::new(1)),
            s3.clone(),
            "shares".into(),
            key.into(),
        )
    };
    let (left, right) = parse("valid")?.await??;
    assert_eq!(left.code.to_base64(), shares.party(1).left_iris_code_shares);
    assert_eq!(
        right.code.to_base64(),
        shares.party(1).right_iris_code_shares
    );

    let error = parse("invalid")?
        .await?
        .err()
        .expect("hash mismatch was accepted");
    assert_eq!(
        error.to_string(),
        "Failed to validate iris shares: hash mismatch"
    );
    server.abort();
    Ok(())
}
