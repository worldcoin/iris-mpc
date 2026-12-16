use crate::services::processors::result_message::send_results_to_sns;
use ampc_server_utils::shutdown_handler::ShutdownHandler;
use aws_sdk_sns::{types::MessageAttributeValue, Client as SNSClient};
use eyre::{bail, Result, WrapErr};
use iris_mpc_common::config::Config;
use iris_mpc_common::helpers::smpc_request::{
    IDENTITY_DELETION_MESSAGE_TYPE, REAUTH_MESSAGE_TYPE, RECOVERY_CHECK_MESSAGE_TYPE,
    RECOVERY_UPDATE_MESSAGE_TYPE, RESET_CHECK_MESSAGE_TYPE, RESET_UPDATE_MESSAGE_TYPE,
    UNIQUENESS_MESSAGE_TYPE,
};
use iris_mpc_common::helpers::smpc_response::{
    IdentityDeletionResult, IdentityMatchCheckResult, IdentityUpdateAckResult, ReAuthResult,
    UniquenessResult,
};

use iris_mpc_common::helpers::sync::ModificationKey::{RequestId, RequestSerialId};
use iris_mpc_common::iris_db::get_dummy_shares_for_deletion;
use iris_mpc_common::job::ServerJobResult;
use iris_mpc_cpu::execution::hawk_main::iris_worker::IrisWorkerPool;
use iris_mpc_cpu::execution::hawk_main::{
    BothEyes, GraphStore, HawkMutation, HawkSearchMode, LEFT, RIGHT,
};
use iris_mpc_store::{ExplicitVersionToken, Store, StoredIrisRef};
use itertools::{izip, Itertools};
use std::{collections::HashMap, sync::Arc, time::Instant};

/// Batch identity and stage timings carried to the result summaries.
pub struct BatchTimings {
    pub batch_id: u64,
    /// Hex-encoded short prefix of the batch hash.
    pub batch_hash: String,
    pub receive_ms: u128,
    pub compute_ms: u128,
}

fn one_indexed_ids_at(ids: &[Vec<u32>], index: usize) -> Option<Vec<u32>> {
    ids.get(index)
        .map(|ids| ids.iter().map(|id| id + 1).collect())
}

fn linear_scan_one_indexed_nonempty_ids_at(
    search_mode: HawkSearchMode,
    ids: &[Vec<u32>],
    index: usize,
) -> Option<Vec<u32>> {
    if search_mode != HawkSearchMode::LinearScan {
        return None;
    }
    ids.get(index)
        .filter(|ids| !ids.is_empty())
        .map(|ids| ids.iter().map(|id| id + 1).collect())
}

fn linear_scan_count_at(
    search_mode: HawkSearchMode,
    counts: &[usize],
    index: usize,
) -> Option<usize> {
    (search_mode == HawkSearchMode::LinearScan)
        .then(|| counts.get(index).copied())
        .flatten()
}

/// Record an iris mutation whose Postgres row does not exist.
///
/// The in-memory registry may already carry a serial ID that was never
/// inserted into `irises` (for example an out-of-range deletion or reset
/// request). Before explicit versioning this was a silent zero-row update;
/// keep the batch alive and make the discrepancy visible instead of exiting
/// all parties on one malformed request.
fn warn_missing_iris_row(kind: &'static str, serial_id: i64) {
    tracing::warn!(
        kind,
        serial_id,
        "{kind} persistence targeted serial id {serial_id}, which has no row in Postgres"
    );
    metrics::counter!("persist_missing_iris_row_total", "kind" => kind).increment(1);
}

/// Processes a ServerJobResult, storing data in the database and sending result messages
/// through SNS.
#[allow(clippy::too_many_arguments)]
pub async fn process_job_result(
    job_result: ServerJobResult<HawkMutation>,
    batch_timings: BatchTimings,
    party_id: usize,
    store: &Store,
    graph_store: &GraphStore,
    worker_pools: &BothEyes<Arc<dyn IrisWorkerPool>>,
    sns_client: &SNSClient,
    config: &Config,
    search_mode: HawkSearchMode,
    uniqueness_result_attributes: &HashMap<String, MessageAttributeValue>,
    reauth_result_attributes: &HashMap<String, MessageAttributeValue>,
    identity_deletion_result_attributes: &HashMap<String, MessageAttributeValue>,
    reset_check_result_attributes: &HashMap<String, MessageAttributeValue>,
    reset_update_result_attributes: &HashMap<String, MessageAttributeValue>,
    recovery_check_result_attributes: &HashMap<String, MessageAttributeValue>,
    recovery_update_result_attributes: &HashMap<String, MessageAttributeValue>,
    shutdown_handler: &ShutdownHandler,
) -> Result<()> {
    let ServerJobResult {
        merged_results,
        request_ids,
        request_types,
        metadata,
        // `matches` / `matches_with_skip_persistence` are misleadingly named — see job.rs.
        // Only meaningful filtered to uniqueness rows, which is what this consumer does.
        matches,
        matches_with_skip_persistence,
        skip_persistence,
        match_ids,
        partial_match_ids_left,
        partial_match_ids_right,
        partial_match_rotation_indices_left,
        partial_match_rotation_indices_right,
        partial_match_counters_left,
        partial_match_counters_right,
        full_face_mirror_match_ids,
        full_face_mirror_partial_match_ids_left,
        full_face_mirror_partial_match_ids_right,
        full_face_mirror_partial_match_counters_left,
        full_face_mirror_partial_match_counters_right,
        left_iris_requests,
        right_iris_requests,
        deleted_ids,
        matched_batch_request_ids,
        successful_reauths,
        reauth_target_indices,
        reauth_or_rule_used,
        mut modifications,
        actor_data: hawk_mutation,
        full_face_mirror_attack_detected,
        identity_update_request_ids,
        identity_update_request_types,
        identity_update_indices,
        identity_update_shares,
        sqs_sequence_numbers,
        ..
    } = job_result;
    let persisted_vector_ids =
        if search_mode == HawkSearchMode::LinearScan && !config.disable_persistence {
            hawk_mutation.persisted_vector_ids()
        } else {
            Vec::new()
        };
    let now = Instant::now();
    let dummy_deletion_shares = get_dummy_shares_for_deletion(party_id);

    // returned serial_ids are 0 indexed, but we want them to be 1 indexed
    let uniqueness_results = merged_results
        .iter()
        .enumerate()
        .filter(|(i, _)| request_types[*i] == UNIQUENESS_MESSAGE_TYPE)
        .map(|(i, &idx_result)| {
            let result_event = UniquenessResult::new(
                party_id,
                match matches[i] {
                    true => None,
                    false => Some(idx_result + 1),
                },
                matches_with_skip_persistence[i],
                request_ids[i].clone(),
                match matches[i] {
                    true => Some(match_ids[i].iter().map(|x| x + 1).collect::<Vec<_>>()),
                    false => None,
                },
                partial_match_ids_left
                    .get(i)
                    .filter(|ids| !ids.is_empty())
                    .map(|ids| ids.iter().map(|x| x + 1).collect::<Vec<_>>()),
                partial_match_ids_right
                    .get(i)
                    .filter(|ids| !ids.is_empty())
                    .map(|ids| ids.iter().map(|x| x + 1).collect::<Vec<_>>()),
                Some(matched_batch_request_ids[i].clone()),
                match partial_match_counters_right.is_empty() {
                    false => Some(partial_match_counters_right[i]),
                    true => None,
                },
                match partial_match_counters_left.is_empty() {
                    false => Some(partial_match_counters_left[i]),
                    true => None,
                },
                partial_match_rotation_indices_left
                    .get(i)
                    .filter(|rotations| !rotations.is_empty())
                    .cloned(),
                partial_match_rotation_indices_right
                    .get(i)
                    .filter(|rotations| !rotations.is_empty())
                    .cloned(),
                linear_scan_one_indexed_nonempty_ids_at(
                    search_mode,
                    &full_face_mirror_match_ids,
                    i,
                ),
                linear_scan_one_indexed_nonempty_ids_at(
                    search_mode,
                    &full_face_mirror_partial_match_ids_left,
                    i,
                ),
                linear_scan_one_indexed_nonempty_ids_at(
                    search_mode,
                    &full_face_mirror_partial_match_ids_right,
                    i,
                ),
                linear_scan_count_at(
                    search_mode,
                    &full_face_mirror_partial_match_counters_left,
                    i,
                ),
                linear_scan_count_at(
                    search_mode,
                    &full_face_mirror_partial_match_counters_right,
                    i,
                ),
                match full_face_mirror_attack_detected.is_empty() {
                    false => full_face_mirror_attack_detected[i],
                    true => false,
                },
            );
            let result_string = serde_json::to_string(&result_event)
                .wrap_err("failed to serialize uniqueness result")?;

            let modification_key = RequestId(result_event.signup_id);
            modifications
                .get_mut(&modification_key)
                .unwrap()
                .mark_completed(
                    !result_event.is_match,
                    &result_string,
                    result_event.serial_id,
                );

            Ok(result_string)
        })
        .collect::<Result<Vec<_>>>()?;

    // Insert non-matching uniqueness queries into the persistent store.
    let (memory_serial_ids, codes_and_masks): (Vec<i64>, Vec<StoredIrisRef>) = matches
        .iter()
        .enumerate()
        .filter_map(
            // Find the indices of non-matching queries in the batch.
            |(query_idx, is_match)| if !is_match { Some(query_idx) } else { None },
        )
        .map(|query_idx| {
            let serial_id = (merged_results[query_idx] + 1) as i64;
            // Get the original vectors from `receive_batch`.
            (
                serial_id,
                StoredIrisRef {
                    id: serial_id,
                    left_code: &left_iris_requests.code[query_idx].coefs[..],
                    left_mask: &left_iris_requests.mask[query_idx].coefs[..],
                    right_code: &right_iris_requests.code[query_idx].coefs[..],
                    right_mask: &right_iris_requests.mask[query_idx].coefs[..],
                },
            )
        })
        .unzip();

    let reauth_results = request_types
        .iter()
        .enumerate()
        .filter(|(_, request_type)| *request_type == REAUTH_MESSAGE_TYPE)
        .map(|(i, _)| {
            let reauth_id = request_ids[i].clone();
            let serial_id = reauth_target_indices.get(&reauth_id).unwrap() + 1;
            let success = successful_reauths[i];
            let persisted = success && !skip_persistence.get(i).copied().unwrap_or(false);
            let result_event = ReAuthResult::new(
                reauth_id.clone(),
                party_id,
                serial_id,
                success,
                match_ids[i].iter().map(|x| x + 1).collect::<Vec<_>>(),
                *reauth_or_rule_used.get(&reauth_id).unwrap(),
                persisted,
            );
            let result_string = serde_json::to_string(&result_event)
                .wrap_err("failed to serialize reauth result")?;

            let modification_key = RequestSerialId(serial_id);
            modifications
                .get_mut(&modification_key)
                .unwrap()
                .mark_completed(persisted, &result_string, None);

            Ok(result_string)
        })
        .collect::<Result<Vec<_>>>()?;

    // handling identity deletion results
    let identity_deletion_results = deleted_ids
        .iter()
        .map(|&idx| {
            let serial_id = idx + 1;
            let result_event = IdentityDeletionResult::new(party_id, serial_id, true);
            let result_string = serde_json::to_string(&result_event)
                .wrap_err("failed to serialize identity deletion result")?;

            let modification_key = RequestSerialId(serial_id);
            modifications
                .get_mut(&modification_key)
                .unwrap()
                .mark_completed(true, &result_string, None);

            Ok(result_string)
        })
        .collect::<Result<Vec<_>>>()?;

    let identity_match_results_by_type = request_types
        .iter()
        .enumerate()
        .filter(|(_, request_type)| {
            matches!(
                request_type.as_str(),
                RESET_CHECK_MESSAGE_TYPE | RECOVERY_CHECK_MESSAGE_TYPE
            )
        })
        .map(|(i, request_type)| {
            let request_id = request_ids[i].clone();
            let result_event = IdentityMatchCheckResult::new(
                request_id.clone(),
                party_id,
                Some(match_ids[i].iter().map(|x| x + 1).collect::<Vec<_>>()),
                one_indexed_ids_at(&partial_match_ids_left, i),
                one_indexed_ids_at(&partial_match_ids_right, i),
                Some(matched_batch_request_ids[i].clone()),
                partial_match_counters_right.get(i).copied(),
                partial_match_counters_left.get(i).copied(),
            );
            let result_string = serde_json::to_string(&result_event)
                .wrap_err("failed to serialize identity match check result")?;

            // Mark the reset check modification as completed.
            // Note that reset_check is only a query and does not persist anything into the database.
            // We store modification so that the SNS result can be replayed.
            let modification_key = RequestId(request_id);
            modifications
                .get_mut(&modification_key)
                .unwrap()
                .mark_completed(false, &result_string, None);

            Ok((request_type.clone(), result_string))
        })
        .collect::<Result<Vec<(String, String)>>>()?
        .into_iter()
        .into_group_map();

    // handling identity update results (reset_update and recovery_update)
    let identity_update_results_by_type = identity_update_request_ids
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let request_id = identity_update_request_ids[i].clone();
            let request_type = identity_update_request_types[i].clone();
            let serial_id = identity_update_indices[i] + 1;
            let result_event =
                IdentityUpdateAckResult::new(request_id.clone(), party_id, serial_id);
            let result_string = serde_json::to_string(&result_event)
                .wrap_err("failed to serialize identity update result")?;
            modifications
                .get_mut(&RequestSerialId(serial_id))
                .unwrap()
                .mark_completed(true, &result_string, None);
            Ok((request_type, result_string))
        })
        .collect::<Result<Vec<(String, String)>>>()?
        .into_iter()
        .into_group_map();

    let persist_total_start = Instant::now();
    let mut iris_tx = store.tx().await?;

    if !codes_and_masks.is_empty() && !config.disable_persistence {
        let step_start = Instant::now();
        let db_serial_ids = store.insert_irises(&mut iris_tx, &codes_and_masks).await?;
        metrics::histogram!("persist_insert_irises_duration")
            .record(step_start.elapsed().as_secs_f64());

        // Check if the serial_ids match between memory and db.
        if memory_serial_ids != db_serial_ids {
            tracing::error!(
                "Serial IDs do not match between memory and db: {:?} != {:?}",
                memory_serial_ids,
                db_serial_ids
            );
            bail!(
                "Serial IDs do not match between memory and db: {:?} != {:?}",
                memory_serial_ids,
                db_serial_ids
            );
        }
    }

    if !config.disable_persistence {
        // Wrap transaction for graph operations
        let mut graph_tx = graph_store.tx_wrap(iris_tx);

        // Linear scan carries mutation metadata only to acknowledge its cold
        // overlay. Persist an empty graph mutation set to retain the existing
        // modification-frontier update without writing graph/WAL rows.
        let graph_mutation = match search_mode {
            HawkSearchMode::Hnsw => hawk_mutation,
            HawkSearchMode::LinearScan => HawkMutation(Vec::new()),
        };
        let step_start = Instant::now();
        graph_mutation
            .persist(&mut graph_tx, &mut modifications)
            .await?;
        metrics::histogram!("persist_graph_mutations_duration")
            .record(step_start.elapsed().as_secs_f64());

        let step_start = Instant::now();
        store
            .update_modifications(
                &mut graph_tx.tx,
                &modifications.values().collect::<Vec<_>>(),
            )
            .await?;
        metrics::histogram!("persist_update_modifications_duration")
            .record(step_start.elapsed().as_secs_f64());

        let has_persisted_reauth = successful_reauths
            .iter()
            .enumerate()
            .any(|(i, success)| *success && !skip_persistence.get(i).copied().unwrap_or(false));
        if has_persisted_reauth || !identity_update_indices.is_empty() || !deleted_ids.is_empty() {
            // Hawk advances the registry version for every accepted mutation,
            // including idempotent writes. Explicitly advance Postgres too;
            // the ordinary trigger is content-sensitive and would otherwise
            // leave repeated deletions (dummy -> dummy) one version behind.
            let mut version_tx = ExplicitVersionToken::enable(&mut graph_tx.tx).await?;

            // persist reauth results into db
            for (i, success) in successful_reauths.iter().enumerate() {
                if !success {
                    continue;
                }
                if skip_persistence.get(i).copied().unwrap_or(false) {
                    tracing::info!(
                        "Skipping reauth persistence for request {} due to skip_persistence",
                        request_ids[i]
                    );
                    continue;
                }
                let reauth_id = request_ids[i].clone();
                // convert from memory index (0-based) to db index (1-based)
                let serial_id = *reauth_target_indices.get(&reauth_id).unwrap() + 1;
                tracing::info!(
                    "Persisting successful reauth update {} into postgres on serial id {} ",
                    reauth_id,
                    serial_id
                );
                let updated = store
                    .update_iris_and_increment_version(
                        &mut version_tx,
                        serial_id as i64,
                        &left_iris_requests.code[i],
                        &left_iris_requests.mask[i],
                        &right_iris_requests.code[i],
                        &right_iris_requests.mask[i],
                    )
                    .await?;
                if !updated {
                    warn_missing_iris_row("reauth", serial_id as i64);
                }
            }

            // persist identity update (reset_update/recovery_update) results into db
            for (idx, shares) in izip!(identity_update_indices, identity_update_shares) {
                // overwrite postgres db with identity update shares.
                // note that both serial_id and postgres db are 1-indexed.
                let serial_id = idx + 1;
                tracing::info!(
                    "Persisting identity update into postgres on serial id {}",
                    serial_id
                );
                let updated = store
                    .update_iris_and_increment_version(
                        &mut version_tx,
                        serial_id as i64,
                        &shares.code_left,
                        &shares.mask_left,
                        &shares.code_right,
                        &shares.mask_right,
                    )
                    .await?;
                if !updated {
                    warn_missing_iris_row("identity_update", serial_id as i64);
                }
            }

            // persist deletion results into db
            for idx in deleted_ids.iter() {
                // overwrite postgres db with dummy shares.
                // note that both serial_id and postgres db are 1-indexed.
                let serial_id = *idx + 1;
                tracing::info!(
                    "Persisting identity deletion into postgres on serial id {}",
                    serial_id
                );
                let updated = store
                    .update_iris_and_increment_version(
                        &mut version_tx,
                        serial_id as i64,
                        &dummy_deletion_shares.0,
                        &dummy_deletion_shares.1,
                        &dummy_deletion_shares.0,
                        &dummy_deletion_shares.1,
                    )
                    .await?;
                if !updated {
                    warn_missing_iris_row("deletion", serial_id as i64);
                }
            }
        }

        commit_job_result(
            graph_tx.tx,
            batch_timings.batch_id,
            config
                .db_backed_ingest
                .then_some(sqs_sequence_numbers.as_slice()),
        )
        .await?;
        metrics::histogram!("persist_total_duration")
            .record(persist_total_start.elapsed().as_secs_f64());

        if !persisted_vector_ids.is_empty() {
            let left_ids = persisted_vector_ids.clone();
            let (left_removed, right_removed) = tokio::join!(
                worker_pools[LEFT].acknowledge_persisted_irises(left_ids),
                worker_pools[RIGHT].acknowledge_persisted_irises(persisted_vector_ids),
            );
            tracing::debug!(
                left_removed,
                right_removed,
                "Acknowledged committed cold-eye mutation overlay entries"
            );
        }
    }
    let persist_ms = persist_total_start.elapsed().as_millis();

    for memory_serial_id in memory_serial_ids {
        tracing::info!("Inserted serial_id: {}", memory_serial_id + 1);
        metrics::gauge!("results_inserted.latest_serial_id").set((memory_serial_id + 1) as f64);
    }

    let n_uniqueness = uniqueness_results.len();
    let n_reauth = reauth_results.len();
    let n_reset_check = identity_match_results_by_type
        .get(RESET_CHECK_MESSAGE_TYPE)
        .unwrap_or(&Vec::new())
        .len();
    let n_recovery_check = identity_match_results_by_type
        .get(RECOVERY_CHECK_MESSAGE_TYPE)
        .unwrap_or(&Vec::new())
        .len();
    let n_reset_update = identity_update_results_by_type
        .get(RESET_UPDATE_MESSAGE_TYPE)
        .unwrap_or(&Vec::new())
        .len();
    let n_recovery_update = identity_update_results_by_type
        .get(RECOVERY_UPDATE_MESSAGE_TYPE)
        .unwrap_or(&Vec::new())
        .len();
    let n_deletion = identity_deletion_results.len();

    send_results_to_sns(
        uniqueness_results,
        &metadata,
        sns_client,
        config,
        uniqueness_result_attributes,
        UNIQUENESS_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        reauth_results,
        &metadata,
        sns_client,
        config,
        reauth_result_attributes,
        REAUTH_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        identity_deletion_results,
        &metadata,
        sns_client,
        config,
        identity_deletion_result_attributes,
        IDENTITY_DELETION_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        identity_match_results_by_type
            .get(RESET_CHECK_MESSAGE_TYPE)
            .unwrap_or(&Vec::new())
            .clone(),
        &metadata,
        sns_client,
        config,
        reset_check_result_attributes,
        RESET_CHECK_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        identity_update_results_by_type
            .get(RESET_UPDATE_MESSAGE_TYPE)
            .unwrap_or(&Vec::new())
            .clone(),
        &metadata,
        sns_client,
        config,
        reset_update_result_attributes,
        RESET_UPDATE_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        identity_match_results_by_type
            .get(RECOVERY_CHECK_MESSAGE_TYPE)
            .unwrap_or(&Vec::new())
            .clone(),
        &metadata,
        sns_client,
        config,
        recovery_check_result_attributes,
        RECOVERY_CHECK_MESSAGE_TYPE,
    )
    .await?;

    send_results_to_sns(
        identity_update_results_by_type
            .get(RECOVERY_UPDATE_MESSAGE_TYPE)
            .unwrap_or(&Vec::new())
            .clone(),
        &metadata,
        sns_client,
        config,
        recovery_update_result_attributes,
        RECOVERY_UPDATE_MESSAGE_TYPE,
    )
    .await?;

    metrics::histogram!("process_job_duration").record(now.elapsed().as_secs_f64());

    // batch_id/hash are shared with RESULT_SUMMARY to correlate the two lines.
    tracing::info!(
        "BATCH_SUMMARY batch_id={} hash={} party={} queries={} receive_ms={} compute_ms={} persist_ms={}",
        batch_timings.batch_id,
        batch_timings.batch_hash,
        party_id,
        request_ids.len(),
        batch_timings.receive_ms,
        batch_timings.compute_ms,
        persist_ms,
    );

    tracing::info!(
        "RESULT_SUMMARY batch_id={} hash={} party={} uniqueness={} reauth={} reset_check={} reset_update={} recovery_update={} deletion={} recovery_check={}",
        batch_timings.batch_id,
        batch_timings.batch_hash,
        party_id,
        n_uniqueness,
        n_reauth,
        n_reset_check,
        n_reset_update,
        n_recovery_update,
        n_deletion,
        n_recovery_check,
    );

    shutdown_handler.decrement_batches_pending_completion();

    Ok(())
}

async fn commit_job_result(
    mut tx: sqlx::Transaction<'_, sqlx::Postgres>,
    batch_id: u64,
    sequences: Option<&[String]>,
) -> Result<()> {
    if let Some(sequences) = sequences {
        use ampc_server_utils::ingestion::{
            mark_ingested_requests_persisted_exact_tx, IngestionCompletionMismatch,
        };
        mark_ingested_requests_persisted_exact_tx(&mut tx, sequences)
            .await
            .inspect_err(|err| {
                if err.is::<IngestionCompletionMismatch>() {
                    metrics::counter!("db_ingest_persist_mark_mismatch").increment(1);
                }
            })
            .wrap_err_with(|| format!("db-backed ingest: batch {batch_id}"))?;
    }

    let step_start = Instant::now();
    tx.commit().await?;
    metrics::histogram!("persist_commit_duration").record(step_start.elapsed().as_secs_f64());
    if let Some(sequences) = sequences {
        let marked = sequences.len() as u64;
        metrics::counter!("db_ingest_rows_persisted").increment(marked);
        tracing::info!(
            "db-backed ingest: marked {marked} ingested request(s) persisted for batch {batch_id}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        linear_scan_count_at, linear_scan_one_indexed_nonempty_ids_at, one_indexed_ids_at,
    };
    use iris_mpc_cpu::execution::hawk_main::HawkSearchMode;

    #[cfg(feature = "db_dependent")]
    #[tokio::test]
    async fn incomplete_ingest_marks_roll_back_job_result() -> eyre::Result<()> {
        use iris_mpc_common::postgres::{run_migrations, AccessMode, PostgresClient};
        use iris_mpc_store::{normalize_sns_sequence_number, test_utils, Store};

        let schema = test_utils::temporary_name();
        let db = PostgresClient::new(&test_utils::test_db_url()?, &schema, AccessMode::ReadWrite)
            .await?;
        run_migrations(&db.pool, false).await?;
        let store = Store::new(&db).await?;
        let sequences = [
            normalize_sns_sequence_number("10")?,
            normalize_sns_sequence_number("20")?,
        ];
        store.insert_ingested_request("10", "body", true).await?;
        store
            .mark_ingested_requests_consumed(&sequences[..1], 7)
            .await?;

        let iris = super::StoredIrisRef {
            id: 1,
            left_code: &[1],
            left_mask: &[2],
            right_code: &[3],
            right_mask: &[4],
        };
        let mut tx = store.tx().await?;
        store.insert_irises(&mut tx, &[iris]).await?;
        let err = super::commit_job_result(tx, 7, Some(&sequences))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("batch 7"));
        assert_eq!(store.count_irises().await?, 0);
        assert_eq!(store.completed_ingested_sequence_number().await?, None);

        super::commit_job_result(store.tx().await?, 7, Some(&sequences[..1])).await?;
        assert_eq!(
            store.completed_ingested_sequence_number().await?.as_ref(),
            Some(&sequences[0])
        );
        test_utils::cleanup(&db, &schema).await
    }

    #[test]
    fn hidden_partial_results_are_absent_instead_of_indexing_an_empty_outer_vector() {
        assert_eq!(one_indexed_ids_at(&[], 0), None);
        assert_eq!(one_indexed_ids_at(&[vec![0, 4]], 0), Some(vec![1, 5]));
    }

    #[test]
    fn full_face_mirror_details_are_exposed_only_by_linear_scan() {
        let ids = [vec![0, 4]];
        let counts = [7];

        assert_eq!(
            linear_scan_one_indexed_nonempty_ids_at(HawkSearchMode::Hnsw, &ids, 0),
            None
        );
        assert_eq!(linear_scan_count_at(HawkSearchMode::Hnsw, &counts, 0), None);
        assert_eq!(
            linear_scan_one_indexed_nonempty_ids_at(HawkSearchMode::LinearScan, &ids, 0),
            Some(vec![1, 5])
        );
        assert_eq!(
            linear_scan_count_at(HawkSearchMode::LinearScan, &counts, 0),
            Some(7)
        );
    }
}
