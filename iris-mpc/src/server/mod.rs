mod candidate;
pub mod drain;
mod handoff;
pub mod reconciliation;
pub mod registry_diff;
mod rollout;

use crate::services::aws::clients::AwsClients;
use crate::services::processors::batch::{receive_batch_stream, spawn_db_backed_ingest_task};
use crate::services::processors::job::{process_job_result, BatchTimings};
use aws_sdk_s3::Client;
use aws_sdk_sns::types::MessageAttributeValue;
use iris_mpc_cpu::checkpoint_protocol::{restart_from_checkpoint, sidecar_main, RestartOutcome};
use iris_mpc_cpu::graph_checkpoint::sync_graph_mutations;
use iris_mpc_cpu::hnsw::GraphMem;
use iris_mpc_cpu::network::mpc::{build_network_handle, NetworkHandleArgs};
use tokio_util::sync::CancellationToken;

use crate::services::processors::modifications_sync::{
    send_last_modifications_to_sns, sync_modifications,
};
use ampc_anon_stats::store::postgres::AccessMode as AnonStatsAccessMode;
use ampc_anon_stats::store::postgres::PostgresClient as AnonStatsPgClient;
use ampc_anon_stats::AnonStatsStore;
use ampc_server_utils::batch_sync::{CURRENT_BATCH_SHA, CURRENT_BATCH_VALID_ENTRIES};
use ampc_server_utils::shutdown_handler::ShutdownHandler;
use ampc_server_utils::{
    delete_messages_until_sequence_num, get_next_sns_seq_num, get_others_sync_state,
    init_heartbeat_task, set_node_ready, start_coordination_server_with_extra_routes,
    wait_for_others_ready, wait_for_startup_barriers, BatchSyncSharedState, TaskMonitor,
};
use chrono::Utc;
use eyre::{bail, eyre, Report, Result, WrapErr};
use iris_mpc_common::config::{CommonConfig, Config, StartupMode};
use iris_mpc_common::helpers::key_pair::SharesEncryptionKeyPairs;
use iris_mpc_common::helpers::smpc_request::{
    IDENTITY_DELETION_MESSAGE_TYPE, REAUTH_MESSAGE_TYPE, RECOVERY_CHECK_MESSAGE_TYPE,
    RECOVERY_UPDATE_MESSAGE_TYPE, RESET_CHECK_MESSAGE_TYPE, RESET_UPDATE_MESSAGE_TYPE,
    UNIQUENESS_MESSAGE_TYPE,
};
use iris_mpc_common::helpers::smpc_response::create_message_type_attribute_map;
use iris_mpc_common::helpers::sqs_s3_helper::upload_file_to_s3;
use iris_mpc_common::helpers::sync::{SyncResult, SyncState};
use iris_mpc_common::job::JobSubmissionHandle;
use iris_mpc_common::postgres::{run_migrations, AccessMode, PostgresClient};
use iris_mpc_cpu::checkpoint_protocol::runner::SidecarConfigWrapper;
use iris_mpc_cpu::execution::hawk_main::iris_worker::IrisWorkerPool;
use iris_mpc_cpu::execution::hawk_main::worker_pool_initializer::{
    DbLoadParams, LocalWorkerPoolInitializer, WorkerPoolInitializer,
};
use iris_mpc_cpu::execution::hawk_main::{
    build_hawk_network_handle, BothEyes, GraphStore, HawkActor, HawkArgs, HawkHandle, HawkOps,
    HawkSearchMode, ServerJobResult, StoreId, HAWK_DISTANCE_MODE,
};
use iris_mpc_cpu::hawkers::aby3::aby3_store::Aby3Store;
use iris_mpc_cpu::hnsw::graph::graph_store::GraphPg;
use iris_mpc_store::cpu_cell::CpuCellHandoffs;
use iris_mpc_store::Store;
use pprof::protos::Message;
use pprof::ProfilerGuardBuilder;
use std::collections::HashMap;
use std::process::exit;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::sync::mpsc::Sender;
use tokio::sync::RwLock;
use tokio::time::timeout;
use uuid::Uuid;

const RNG_SEED_INIT_DB: u64 = 42;
pub const SQS_POLLING_INTERVAL: Duration = Duration::from_secs(1);
pub const MAX_CONCURRENT_REQUESTS: usize = 32;
const PEER_ROUND_TIMEOUT: Duration = Duration::from_secs(10);
const CHECKPOINT_WINDOW: usize = 10;

/// Main logic for initialization and execution of AMPC iris uniqueness server
/// nodes.
pub async fn server_main(config: Config) -> Result<()> {
    server_main_with_search_mode(config, HawkSearchMode::Hnsw).await
}

/// Run the production service with the exact CPU linear-scan backend. This is
/// the drop-in service entrypoint that replaces the CUDA actor while retaining
/// the existing queue, persistence, coordination, and response pipeline.
pub async fn linear_scan_server_main(config: Config) -> Result<()> {
    server_main_with_search_mode(config, HawkSearchMode::LinearScan).await
}

async fn server_main_with_search_mode(config: Config, search_mode: HawkSearchMode) -> Result<()> {
    if config.startup_mode == StartupMode::Candidate {
        candidate::validate_config(&config, search_mode)?;
    }
    let shutdown = init_shutdown_handler(&config).await;
    let rollout = if search_mode == HawkSearchMode::LinearScan {
        rollout::Rollout::new(&config, shutdown.clone())
    } else {
        rollout::Rollout::default()
    };
    let run = async {
        if config.startup_mode == StartupMode::Candidate {
            candidate::run(config, shutdown, rollout.clone()).await
        } else {
            Box::pin(run_server(config, search_mode, shutdown, None, &rollout)).await
        }
    };
    let result = tokio::select! {
        result = run => result,
        never = rollout.refresh() => match never {},
    };
    rollout.set_phase(if result.is_ok() {
        rollout::Phase::Stopping
    } else {
        rollout::Phase::Failed
    });
    result
}

struct PreparedServer {
    config: Config,
    search_mode: HawkSearchMode,
    iris_store: Store,
    aws_clients: AwsClients,
    shares_encryption_key_pair: Arc<SharesEncryptionKeyPairs>,
    background_tasks: TaskMonitor,
    shutdown_handler: Arc<ShutdownHandler>,
    hawk_handle: HawkHandle,
    tx_results: Sender<(BatchTimings, ServerJobResult)>,
    current_batch_id_atomic: Arc<AtomicU64>,
    batch_sync_shared_state: Arc<tokio::sync::Mutex<BatchSyncSharedState>>,
    drain: Option<Arc<drain::Drain>>,
}

async fn run_server(
    config: Config,
    search_mode: HawkSearchMode,
    shutdown_handler: Arc<ShutdownHandler>,
    slot: Option<&mut candidate::ServingSlot>,
    rollout: &rollout::Rollout,
) -> Result<()> {
    let deadline = slot
        .as_ref()
        .and_then(|slot| slot.promotion.as_ref())
        .map(|promotion| promotion.deadline);
    let startup = prepare_server(config, search_mode, shutdown_handler, slot, rollout);
    let prepared = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, startup)
            .await
            .wrap_err("candidate activation deadline exceeded")??,
        None => startup.await?,
    };
    match prepared {
        Some(prepared) => prepared.run(rollout).await,
        None => Ok(()),
    }
}

async fn prepare_server(
    config: Config,
    search_mode: HawkSearchMode,
    shutdown_handler: Arc<ShutdownHandler>,
    mut slot: Option<&mut candidate::ServingSlot>,
    rollout: &rollout::Rollout,
) -> Result<Option<PreparedServer>> {
    let mut promotion = slot.as_mut().and_then(|slot| slot.promotion.take());
    let slot = slot.as_deref();
    tracing::info!(
        ?search_mode,
        "Starting AMPC CPU server with configuration: {:?}",
        config
    );

    process_config(&config, search_mode)?;

    if config.db_backed_ingest && config.disable_persistence {
        bail!(
            "db_backed_ingest=true is incompatible with disable_persistence=true: ingested request claims would never be marked persisted and would be re-formed on every restart"
        );
    }

    if config.db_backed_ingest && !(0..=20).contains(&config.db_ingest_sqs_wait_secs) {
        bail!(
            "db_ingest_sqs_wait_secs must be within SQS's accepted 0..=20 range, got {}: every receive would fail and ingest would idle with warn-only logs",
            config.db_ingest_sqs_wait_secs
        );
    }

    if config.db_backed_ingest && !config.enable_modifications_sync {
        bail!(
            "db_backed_ingest=true requires enable_modifications_sync=true: the boot-time \
             fleet-frontier skip-ahead marks rows persisted whose EFFECTS (irises/graph) only \
             reach this party via the modifications roll-forward. With sync disabled, an \
             asymmetric-commit recovery would reconcile bookkeeping without the data — silent \
             cross-party data divergence instead of a loud wedge."
        );
    }

    let (iris_store, graph_store, handoff) = if promotion.is_some() {
        let db = config
            .database
            .as_ref()
            .ok_or_else(|| eyre!("missing candidate database"))?;
        let postgres = PostgresClient::new(
            &db.url,
            &config.get_gpu_db_schema(),
            AccessMode::ExistingSchema,
        )
        .await?;
        let store = Store::new(&postgres).await?;
        let graph = GraphStore::new(&postgres).await?;
        let deployment = Uuid::parse_str(
            &config
                .cpu_cell
                .as_ref()
                .ok_or_else(|| eyre!("missing candidate cell"))?
                .deployment_id,
        )?;
        let handoff = Arc::new(ManagedHandoff {
            handoffs: CpuCellHandoffs::new(postgres.pool.clone(), &config.get_gpu_db_schema())?,
            deployment,
        });
        (store, graph, Some(handoff))
    } else {
        let (store, graph) = prepare_stores(&config, search_mode).await?;
        let handoff = initialize_handoff(&config, search_mode, &store.pool).await?;
        (store, graph, handoff)
    };

    let aws_clients = init_aws_services(&config).await?;
    let shares_encryption_key_pair =
        Arc::new(get_shares_encryption_key_pair(&config, &aws_clients).await?);
    let sns_attributes_maps = init_sns_attributes_maps()?;

    let my_state = if let (Some(slot), Some(promotion)) = (slot, &promotion) {
        let completion = slot.coordinator.agreed_completion().await?;
        let workers = promotion
            .workers
            .as_ref()
            .ok_or_else(|| eyre!("candidate workers already consumed"))?;
        SyncState {
            db_len: workers.registries[0].read().await.size as u64,
            modifications: vec![],
            next_sns_sequence_num: None,
            common_config: CommonConfig::from(config.clone()),
            graph_mutation_bytes: vec![],
            max_persisted_sequence_number: completion.watermark,
            dh_nonce: None,
        }
    } else {
        maybe_seed_random_shares(&config, &iris_store).await?;
        check_store_consistency(&config, &iris_store).await?;
        build_sync_state(
            &config,
            &aws_clients,
            &iris_store,
            &graph_store,
            search_mode,
        )
        .await?
    };

    let mut background_tasks = TaskMonitor::new();

    // Initialize shared current_batch_id
    let current_batch_id_atomic = Arc::new(AtomicU64::new(0));

    // Initialize shared batch sync state
    let batch_sync_shared_state =
        Arc::new(tokio::sync::Mutex::new(BatchSyncSharedState::default()));

    let server_coord_config = config
        .server_coordination
        .clone()
        .unwrap_or_else(|| panic!("Server coordination config is required for server operation"));

    tracing::info!(
        "Server coordination config loaded: party_id={}, healthcheck_ports={:?}",
        server_coord_config.party_id,
        server_coord_config.healthcheck_ports
    );

    let drain = if search_mode == HawkSearchMode::LinearScan {
        if config.cpu_drain_timeout_secs == 0 {
            bail!("cpu_drain_timeout_secs must be positive");
        }
        let drain = drain::Drain::new(
            config.party_id,
            Duration::from_secs(config.cpu_drain_timeout_secs),
            config.db_backed_ingest,
        );
        if let Some(handoff) = &handoff {
            drain.require_durable_seal(handoff.clone());
        }
        Some(drain)
    } else {
        None
    };
    let mut handoff_coordinator = match slot {
        Some(slot) => Some(slot.coordinator.clone()),
        None => handoff::Coordinator::new(&config, Uuid::nil(), drain.clone())?
            .map(|coordinator| coordinator.with_rollout(rollout.clone())),
    };
    let extra_routes = drain.as_ref().map(|drain| {
        let routes = drain.routes();
        match &handoff_coordinator {
            Some(coordinator) => routes.merge(coordinator.routes()),
            None => routes,
        }
    });
    let (is_ready_flag, verified_peers, my_uuid) = start_coordination_server_with_extra_routes(
        &server_coord_config,
        &mut background_tasks,
        &shutdown_handler,
        &my_state,
        Some(batch_sync_shared_state.clone()),
        extra_routes,
    )
    .await;
    if let Some(drain) = &drain {
        drain.initialize(my_uuid.clone(), is_ready_flag.clone());
    }
    if let Some(slot) = slot {
        let process = Uuid::parse_str(&my_uuid)?;
        handoff_coordinator = Some(
            slot.coordinator
                .bind_serving(
                    &config,
                    process,
                    drain
                        .clone()
                        .ok_or_else(|| eyre!("missing promoted drain"))?,
                )
                .await?,
        );
        slot.bind_status(process, is_ready_flag.clone()).await;
    }
    tracing::info!("Coordination server started");

    // Startup barriers: un-ready sync + full mutual peer visibility
    wait_for_startup_barriers(&server_coord_config, &verified_peers, &my_uuid).await?;

    let sync_result = get_sync_result(&config, &my_state).await?;
    sync_result.check_common_config()?;

    if promotion.is_none() {
        // A prepared record can be rolled forward. A missing record cannot.
        if config.enable_modifications_sync {
            sync_result.check_committed_history()?;
            let mut tx = sync_modifications(
                &config,
                &iris_store,
                &aws_clients,
                &shares_encryption_key_pair,
                sync_result.clone(),
            )
            .await?;
            // Insert the WAL entries so that init_hawk_actor rolls the graph forward to
            // the correct height. Share the modifications-sync transaction so a crash
            // cannot leave the iris store ahead of the WAL. Linear scan has no graph WAL.
            if search_mode == HawkSearchMode::Hnsw {
                sync_graph_mutations(&sync_result, &graph_store, &mut tx).await?;
            }
            tx.commit().await?;
        }
        if shutdown_handler.is_shutting_down() {
            tracing::warn!("Shutting down has been triggered");
            return Ok(None);
        }
    }
    let mut hawk_actor = if let Some(promotion) = promotion.as_mut() {
        let workers = promotion
            .workers
            .take()
            .ok_or_else(|| eyre!("candidate workers already consumed"))?;
        promote_actor(&config, workers, &shutdown_handler).await?
    } else {
        init_hawk_actor(
            &config,
            &aws_clients.checkpoint_s3_client,
            &config.graph_checkpoint_bucket_name,
            &iris_store,
            &graph_store,
            &shutdown_handler,
            search_mode,
        )
        .await?
    };

    if let Some(slot) = slot {
        slot.loaded(hawk_actor.db_size().await).await;
    }
    if let Some(url) = config.get_anon_stats_db_url() {
        let schema = config.get_anon_stats_db_schema();
        let anon_store = if promotion.is_some() {
            let client = PostgresClient::new(&url, &schema, AccessMode::ExistingSchema).await?;
            AnonStatsStore {
                pool: client.pool,
                schema_name: client.schema_name,
            }
        } else {
            let client =
                AnonStatsPgClient::new(&url, &schema, AnonStatsAccessMode::ReadWrite).await?;
            AnonStatsStore::new(&client, false).await?
        };
        hawk_actor.set_anon_stats_store(Some(anon_store));
    } else {
        tracing::warn!(
                "Anon stats persistence enabled but no anon stats database configured; skipping DB writes"
            );
    }

    background_tasks.check_tasks();

    let results_persistence = ResultsPersistence {
        iris_store: iris_store.clone(),
        graph_store,
        search_mode,
        candidate_started: promotion.as_ref().map(|promotion| promotion.started),
        worker_pools: [
            hawk_actor.worker_pool(StoreId::Left),
            hawk_actor.worker_pool(StoreId::Right),
        ],
    };
    let tx_results = start_results_thread(
        &config,
        results_persistence,
        &aws_clients,
        &mut background_tasks,
        &shutdown_handler,
        sns_attributes_maps,
        drain.clone(),
    )
    .await?;

    let verified_peers = verified_peers.lock().await.clone();
    init_heartbeat_task(
        &server_coord_config,
        &mut background_tasks,
        &shutdown_handler,
        verified_peers.clone(),
    )
    .await?;
    background_tasks.check_tasks();

    if let Some(drain) = &drain {
        let mut cohort = verified_peers.clone();
        cohort.insert(my_uuid.clone());
        let drain = drain.clone();
        let config = server_coord_config.clone();
        background_tasks.spawn(async move { drain.coordinate(config, cohort).await });
    }
    // Session/network initialization must finish before activation or readiness.
    let hawk_handle = HawkHandle::new(hawk_actor).await?;
    // Workers must load the committed iris and graph changes before comparing
    // state. Until that succeeds, leave the queue, claims and peer frontier alone.
    // On retry, completed modifications are not applied twice and the fleet
    // frontier is recomputed from the parties' durable completion records.
    if promotion.is_none() {
        if shutdown_handler.is_shutting_down() {
            return Ok(None);
        }
        if config.db_backed_ingest {
            let fleet_frontier = sync_result.max_persisted_sequence_number();
            let marked = if let Some(frontier) = &fleet_frontier {
                iris_store
                    .mark_ingested_requests_persisted_up_to(frontier)
                    .await
                    .wrap_err("failed to skip-ahead ingested rows to fleet frontier")?
            } else {
                0
            };
            if marked > 0 {
                tracing::warn!(
                    frontier = ?fleet_frontier,
                    "Skip-ahead: marked {} ingested row(s) persisted with recovered modification effects",
                    marked
                );
                metrics::counter!("db_ingest_frontier_skip_ahead").increment(marked);
            }
        }

        if config.enable_modifications_replay {
            // replay last `max_modification_lookback` modifications to SNS
            if let Err(e) = send_last_modifications_to_sns(
                &iris_store,
                &aws_clients.sns_client,
                &config,
                config.max_modifications_lookback,
            )
            .await
            {
                tracing::error!("Failed to replay last modifications: {:?}", e);
                if let Some(drain) = &drain {
                    drain.block("startup SNS replay failed earlier in this process");
                }
            }
        }

        if config.db_backed_ingest {
            // Release remaining unpersisted claims (all above the fleet
            // frontier = no party persisted them = the symmetric-crash case).
            // Deterministic re-formation picks them up identically everywhere.
            let released = iris_store
                .reset_unpersisted_ingested_claims()
                .await
                .wrap_err("failed to reset unpersisted ingested claims on startup")?;
            if released > 0 {
                tracing::warn!(
                "Released {} unpersisted ingested request claim(s) from a crashed/restarted batch; they will be re-formed",
                released
            );
                metrics::counter!("db_ingest_claims_released").increment(released);
            } else {
                tracing::info!("No unpersisted ingested request claims to release on startup");
            }

            // Skip the startup queue trim: with DB-backed ingest, queues are
            // transient buffers with party-dependent ingest offsets, so cross-party
            // queue-position comparison is meaningless (an already-drained queue
            // reports None and max_sns_sequence_num panics on mixed states) and the
            // trim could delete messages a lagging party has not yet ingested.
            // Dedup of redeliveries is handled by the ingest's PK ON CONFLICT;
            // already-processed rows are excluded by persisted_at.
            tracing::info!("db-backed ingest enabled; skipping startup SQS queue sync/trim");
        } else {
            sync_sqs_queues(&config, &sync_result, &aws_clients).await?;
        }
    }
    let activation_cohort = if let (Some(promotion), Some(handoff), Some(coordinator)) =
        (&promotion, &handoff, &handoff_coordinator)
    {
        rollout.set_phase(rollout::Phase::WaitingForAgreement);
        coordinator.activate_candidate(&handoff.handoffs).await?;
        let expected = serving_processes(&server_coord_config, &my_uuid, &verified_peers).await?;
        coordinator
            .serving_barrier(&expected, &promotion.context, promotion.deadline)
            .await?;
        Some(expected)
    } else {
        None
    };
    if let Some(drain) = &drain {
        drain.mark_ready();
    } else {
        set_node_ready(is_ready_flag);
    }
    tokio::select! {
        biased;
        _ = shutdown_handler.wait_for_shutdown() => return Ok(None),
        result = wait_for_others_ready(&server_coord_config, verified_peers.clone()) => result?,
    }
    if let Some(expected) = &activation_cohort {
        eyre::ensure!(
            serving_processes(&server_coord_config, &my_uuid, &verified_peers).await? == *expected,
            "serving health cohort changed before intake"
        );
    }
    if let (Some(coordinator), Some(handoff)) = (handoff_coordinator, handoff) {
        coordinator.mark_ready(Uuid::parse_str(&my_uuid)?).await;
        if let Some(slot) = slot {
            slot.mark_serving().await;
        }
        let shutdown = shutdown_handler.clone();
        background_tasks.spawn(async move {
            coordinator
                .run_source(handoff.handoffs.clone(), shutdown)
                .await;
            Ok(())
        });
    }

    background_tasks.check_tasks();

    Ok(Some(PreparedServer {
        config,
        search_mode,
        iris_store,
        aws_clients,
        shares_encryption_key_pair,
        background_tasks,
        shutdown_handler,
        hawk_handle,
        tx_results,
        current_batch_id_atomic,
        batch_sync_shared_state,
        drain,
    }))
}

impl PreparedServer {
    async fn run(self, rollout: &rollout::Rollout) -> Result<()> {
        let PreparedServer {
            config,
            search_mode,
            iris_store,
            aws_clients,
            shares_encryption_key_pair,
            background_tasks,
            shutdown_handler,
            hawk_handle,
            tx_results,
            current_batch_id_atomic,
            batch_sync_shared_state,
            drain,
        } = self;
        // ensure sidecar doesn't outlive main
        let sidecar_ct = CancellationToken::new();
        let main_finished = sidecar_ct.clone();
        let config = Arc::new(RwLock::new(config));
        let config2 = config.clone();

        let main_future = async move {
            let config = config2.read().await;
            let r = run_main_server_loop(
                &config,
                &iris_store,
                &aws_clients,
                shares_encryption_key_pair,
                background_tasks,
                &shutdown_handler,
                hawk_handle,
                tx_results,
                current_batch_id_atomic.clone(),
                batch_sync_shared_state,
                drain,
                rollout,
            )
            .await;
            main_finished.cancel();
            r
        };

        let sidecar_future = async move {
            if search_mode == HawkSearchMode::LinearScan {
                return Ok(());
            }
            let config = config.read().await;
            // ensure the sidecar specific setup code only runs if sidecar is enabled in the config
            // if sidecar returns an error, log it and return Ok so that it doesn't interfere with server_main()
            let sidecar_config = match SidecarConfigWrapper::load_config("SIDECAR") {
                Ok(r) => r,
                Err(e) => {
                    tracing::error!("failed to parse sidecar config: {e}");
                    return Ok(());
                }
            };
            let Some(mut sc_config) = sidecar_config.config else {
                return Ok(());
            };

            // Keep S3 prefix / metric labels aligned with the network identity.
            sc_config.party_id = config.party_id;

            let result: Result<()> = async {
                let aws_clients = AwsClients::new(&config)
                    .await
                    .wrap_err("failed to create AWS clients")?;
                // the sidecar needs its own graph store and this function transforms config to the
                // appropriate schema name when creating the pg client
                let (_iris_store, graph_store) = prepare_stores(&config, HawkSearchMode::Hnsw)
                    .await
                    .wrap_err("failed to prepare stores")?;
                let network_args = NetworkHandleArgs {
                    party_index: config.party_id,
                    addresses: sidecar_config.addresses.clone(),
                    outbound_addresses: sidecar_config.addresses,
                    connection_parallelism: sidecar_config.connection_parallelism,
                    request_parallelism: sidecar_config.request_parallelism,
                    sessions_per_request: 1, // these aren't used by the sidecar
                    tls: config.tls.clone(),
                };
                let mut network_handle = build_network_handle(network_args, sidecar_ct.clone())
                    .await
                    .wrap_err("failed to build network handle")?;
                sidecar_main(
                    sc_config,
                    &graph_store,
                    &aws_clients.checkpoint_s3_client,
                    &mut network_handle,
                    sidecar_ct,
                )
                .await
                .wrap_err("sidecar_main exited with error")?;
                Ok(())
            }
            .await;
            if let Err(e) = result {
                tracing::error!("sidecar: {e:#}");
            }
            Ok(())
        };

        tokio::try_join!(main_future, sidecar_future)?;
        Ok(())
    }
}

/// Initializes shutdown handler, which waits for shutdown signals or function
/// calls and provides a light mechanism for gracefully finishing ongoing query
/// batches before exiting.
async fn init_shutdown_handler(config: &Config) -> Arc<ShutdownHandler> {
    let shutdown_handler = Arc::new(ShutdownHandler::new(
        config.shutdown_last_results_sync_timeout_secs,
    ));
    shutdown_handler.register_signal_handler().await;

    shutdown_handler
}

/// Validates server config and initializes associated static state.
fn process_config(config: &Config, search_mode: HawkSearchMode) -> Result<()> {
    match search_mode {
        HawkSearchMode::Hnsw if config.cpu_database.is_none() => {
            panic!("Missing CPU dB config settings")
        }
        HawkSearchMode::LinearScan if config.database.is_none() => {
            panic!("Missing GPU-compatible dB config settings")
        }
        _ => {}
    }
    validate_full_scan_side_switching(config.full_scan_side_switching_enabled, search_mode)?;
    validate_persistence_enabled(config.disable_persistence, search_mode)?;
    validate_quantum_box_config(config)?;
    // Load batch_size config
    tracing::info!("Set max batch size to {}", config.max_batch_size);
    Ok(())
}

/// The non-resident eye is served from Postgres plus an overlay of mutations
/// whose transactions have not committed yet; that overlay is only released
/// by result persistence. Without persistence nothing ever releases it and it
/// would grow by one iris per mutation for the process lifetime.
fn validate_persistence_enabled(
    disable_persistence: bool,
    search_mode: HawkSearchMode,
) -> Result<()> {
    if search_mode == HawkSearchMode::LinearScan && disable_persistence {
        bail!(
            "exact CPU linear-scan mode requires persistence: the database-backed eye's \
             mutation overlay is released only when results are persisted \
             (SMPC__DISABLE_PERSISTENCE=false)"
        );
    }
    Ok(())
}

/// The CUDA actor can alternate the full-scan eye between batches. The CPU
/// backend keeps one eye resident for the process lifetime and only changes
/// it through `SMPC__FULL_SCAN_SIDE` on a coordinated restart, so accepting
/// the (default-on) switching flag would silently diverge from the configured
/// GPU behavior instead of failing at startup.
fn validate_full_scan_side_switching(
    switching_enabled: bool,
    search_mode: HawkSearchMode,
) -> Result<()> {
    if search_mode == HawkSearchMode::LinearScan && switching_enabled {
        bail!(
            "exact CPU linear-scan mode does not support full-scan side switching; \
             set SMPC__FULL_SCAN_SIDE_SWITCHING_ENABLED=false and select the resident \
             eye with SMPC__FULL_SCAN_SIDE on all parties"
        );
    }
    Ok(())
}

pub(super) struct ManagedHandoff {
    handoffs: CpuCellHandoffs,
    deployment: Uuid,
}

async fn initialize_handoff(
    config: &Config,
    search_mode: HawkSearchMode,
    pool: &sqlx::PgPool,
) -> Result<Option<Arc<ManagedHandoff>>> {
    if config.cpu_cell.is_some() && search_mode != HawkSearchMode::LinearScan {
        bail!("CPU handoff is supported only by linear scan");
    }
    let schema = match search_mode {
        HawkSearchMode::Hnsw => config.get_cpu_db_schema(),
        HawkSearchMode::LinearScan => config.get_gpu_db_schema(),
    };
    let handoffs = CpuCellHandoffs::new(pool.clone(), &schema)?;
    let managed = handoffs.is_managed().await?;
    if !managed && config.cpu_cell.is_none() {
        return Ok(None);
    }
    let identity = config
        .cpu_cell
        .as_ref()
        .ok_or_else(|| eyre!("CPU handoff schema requires cpu_cell configuration"))?;
    if search_mode != HawkSearchMode::LinearScan
        || config.fake_db_size > 0
        || config.init_db_size > 0
        || config.clear_db_before_init
        || !config.db_backed_ingest
        || config.disable_persistence
    {
        bail!("CPU handoff requires persistent linear scan, DB-backed intake and no seed/clear operations");
    }
    let deployment =
        Uuid::parse_str(&identity.deployment_id).wrap_err("invalid CPU deployment UUID")?;
    if managed {
        handoffs
            .check_startup(deployment, config.startup_mode == StartupMode::Candidate)
            .await?;
    }
    Ok(Some(Arc::new(ManagedHandoff {
        handoffs,
        deployment,
    })))
}

/// Returns initialized PostgreSQL clients for interacting
/// with iris share and HNSW graph stores.
async fn prepare_stores(
    config: &Config,
    search_mode: HawkSearchMode,
) -> Result<(Store, GraphPg<Aby3Store<HawkOps>>), Report> {
    let (schema_name, db_config) = match search_mode {
        HawkSearchMode::Hnsw => (
            config.get_cpu_db_schema(),
            config
                .cpu_database
                .as_ref()
                .ok_or(eyre!("Missing CPU database config"))?,
        ),
        // Preserve the deployed GPU service's database and schema contract;
        // only the compute actor changes.
        HawkSearchMode::LinearScan => (
            config.get_gpu_db_schema(),
            config
                .database
                .as_ref()
                .ok_or(eyre!("Missing GPU-compatible database config"))?,
        ),
    };
    let hawk_postgres_client =
        PostgresClient::new(&db_config.url, &schema_name, AccessMode::ReadWrite).await?;
    run_migrations(
        &hawk_postgres_client.pool,
        db_config.ignore_missing_migrations,
    )
    .await?;

    let iris_store = Store::new(&hawk_postgres_client).await?;
    let graph_store = GraphStore::new(&hawk_postgres_client).await?;

    Ok((iris_store, graph_store))
}

/// Returns AWS service clients for SQS, SNS, S3, and Secrets Manager.
async fn init_aws_services(config: &Config) -> Result<AwsClients> {
    tracing::info!("Initialising AWS services");
    AwsClients::new(config).await
}

fn validate_quantum_box_config(config: &Config) -> Result<()> {
    if !config.quantum_box_decryption_enabled && config.quantum_box_private_key_region.is_some() {
        return Err(eyre!(
            "SMPC__QUANTUM_BOX_PRIVATE_KEY_REGION is set while SMPC__QUANTUM_BOX_DECRYPTION_ENABLED is false"
        ));
    }
    Ok(())
}

/// Returns a party's keypair used to decrypt iris code secret shares from SQS input queue.
async fn get_shares_encryption_key_pair(
    config: &Config,
    aws_clients: &AwsClients,
) -> Result<SharesEncryptionKeyPairs> {
    validate_quantum_box_config(config)?;

    let key_pair_result = if config.quantum_box_decryption_enabled {
        SharesEncryptionKeyPairs::from_storage_with_quantum_box(
            aws_clients.secrets_manager_client.clone(),
            aws_clients.quantum_box_secrets_manager_client.clone(),
            &config.environment,
            "iris-mpc",
            config.party_id,
            true,
        )
        .await
    } else {
        SharesEncryptionKeyPairs::from_storage(
            aws_clients.secrets_manager_client.clone(),
            &config.environment,
            "iris-mpc",
            config.party_id,
        )
        .await
    };

    if let Err(e) = &key_pair_result {
        tracing::error!("Failed to initialize shares encryption key pairs: {:?}", e);
    }

    Ok(key_pair_result?)
}

struct SnsAttributesMaps {
    uniqueness_result_attributes: HashMap<String, MessageAttributeValue>,
    reauth_result_attributes: HashMap<String, MessageAttributeValue>,
    reset_check_result_attributes: HashMap<String, MessageAttributeValue>,
    reset_update_result_attributes: HashMap<String, MessageAttributeValue>,
    identity_deletion_result_attributes: HashMap<String, MessageAttributeValue>,
    recovery_check_result_attributes: HashMap<String, MessageAttributeValue>,
    recovery_update_result_attributes: HashMap<String, MessageAttributeValue>,
}

/// Returns a set of attribute maps used to interact with AWS SNS.
fn init_sns_attributes_maps() -> Result<SnsAttributesMaps> {
    let uniqueness_result_attributes = create_message_type_attribute_map(UNIQUENESS_MESSAGE_TYPE);
    let reauth_result_attributes = create_message_type_attribute_map(REAUTH_MESSAGE_TYPE);
    let reset_check_result_attributes = create_message_type_attribute_map(RESET_CHECK_MESSAGE_TYPE);
    let reset_update_result_attributes = create_message_type_attribute_map(
        iris_mpc_common::helpers::smpc_request::RESET_UPDATE_MESSAGE_TYPE,
    );
    let identity_deletion_result_attributes =
        create_message_type_attribute_map(IDENTITY_DELETION_MESSAGE_TYPE);
    let recovery_check_result_attributes =
        create_message_type_attribute_map(RECOVERY_CHECK_MESSAGE_TYPE);
    let recovery_update_result_attributes =
        create_message_type_attribute_map(RECOVERY_UPDATE_MESSAGE_TYPE);
    Ok(SnsAttributesMaps {
        uniqueness_result_attributes,
        reauth_result_attributes,
        reset_check_result_attributes,
        reset_update_result_attributes,
        identity_deletion_result_attributes,
        recovery_check_result_attributes,
        recovery_update_result_attributes,
    })
}

/// Seeds iris dB with random shares.
///
/// Note: seeds only if store length is 0 and `config.init_db_size` > 0.
async fn maybe_seed_random_shares(config: &Config, iris_store: &Store) -> Result<()> {
    let store_len = iris_store.count_irises().await?;
    if store_len == 0 && config.init_db_size > 0 {
        tracing::info!(
            "Initialize persistent iris DB with {} randomly generated shares",
            config.init_db_size
        );
        tracing::info!("Resetting the db: {}", config.clear_db_before_init);
        iris_store
            .init_db_with_random_shares(
                RNG_SEED_INIT_DB,
                config.party_id,
                config.init_db_size,
                config.clear_db_before_init,
            )
            .await?
    }

    Ok(())
}

/// Conducts consistency checks on iris shares store.
async fn check_store_consistency(config: &Config, iris_store: &Store) -> Result<()> {
    let store_len = iris_store.count_irises().await?;
    tracing::info!("Size of the database after init: {}", store_len);

    // Check if the sequence id is consistent with the number of irises
    let max_serial_id = iris_store.get_max_serial_id().await?;
    if max_serial_id != store_len {
        tracing::error!(
            "Detected inconsistency between max serial id {} and db size {}.",
            max_serial_id,
            store_len
        );

        bail!(
            "Detected inconsistency between max serial id {} and db size {}.",
            max_serial_id,
            store_len
        );
    }

    if store_len > config.max_db_size {
        tracing::error!("Database size exceeds maximum allowed size: {}", store_len);
        bail!("Database size exceeds maximum allowed size: {}", store_len);
    }

    Ok(())
}

/// Build this node's synchronization state, which is compared against the
/// states provided by the other MPC nodes to reconstruct a consistent initial
/// state for MPC operation.
async fn build_sync_state(
    config: &Config,
    aws_clients: &AwsClients,
    store: &Store,
    graph_store: &GraphPg<Aby3Store<HawkOps>>,
    search_mode: HawkSearchMode,
) -> Result<SyncState> {
    let db_len = store.count_irises().await? as u64;
    let modifications = store
        .last_modifications(config.max_modifications_lookback)
        .await?;
    // Under DB-backed ingest the queue is a transient buffer with party-local
    // offsets: the peeked head sequence number is meaningless cross-party (its
    // only consumer, sync_sqs_queues, is skipped) and the peek itself
    // hard-errors on a corrupt head message — a boot crashloop for a failure
    // the ingest-side quarantine already handles.
    let next_sns_sequence_num = if config.db_backed_ingest {
        None
    } else {
        get_next_sns_seq_num(
            &aws_clients.sqs_client,
            &config.requests_queue_url,
            config.sqs_sync_long_poll_seconds,
        )
        .await?
    };
    let common_config = CommonConfig::from(config.clone());

    let max_persisted_sequence_number = if config.db_backed_ingest {
        store.reconcile_completed_ingested_sequence_number().await?
    } else {
        None
    };

    // Fetch graph mutations for all modifications in the lookback window so
    // they can be exchanged with the other parties via the SyncState payload.
    // We only need mutations starting from the oldest modification we track.
    let graph_mutation_bytes = if search_mode == HawkSearchMode::LinearScan {
        vec![]
    } else if let Some(min_id) = modifications.iter().map(|m| m.id).min() {
        let mutation_map: HashMap<i64, Vec<u8>> = graph_store
            .get_hawk_graph_mutations_from(min_id)
            .await?
            .into_iter()
            .map(|row| (row.modification_id, row.serialized_mutations))
            .collect();
        modifications
            .iter()
            .map(|m| mutation_map.get(&m.id).cloned())
            .collect()
    } else {
        vec![]
    };

    tracing::info!("Database store length is: {}", db_len);

    Ok(SyncState {
        db_len,
        modifications,
        next_sns_sequence_num,
        common_config,
        graph_mutation_bytes,
        max_persisted_sequence_number,
        // Not applicable to the CPU path: Hawk derives fresh PRF seeds per
        // session (`setup_replicated_prf`), so there is nothing to refresh.
        dh_nonce: None,
    })
}

async fn get_sync_result(config: &Config, my_state: &SyncState) -> Result<SyncResult> {
    let server_coord_config = config.server_coordination.clone().unwrap();
    let mut all_states = vec![my_state.clone()];
    all_states.extend(get_others_sync_state(&server_coord_config).await?);
    let sync_result = SyncResult::new(my_state.clone(), all_states);
    Ok(sync_result)
}

/// Delete stale SQS messages in requests queue with sequence number older than the most recent
/// sequence number seen by any MPC party.
async fn sync_sqs_queues(
    config: &Config,
    sync_result: &SyncResult,
    aws_clients: &AwsClients,
) -> Result<()> {
    let max_sqs_sequence_num = sync_result.max_sns_sequence_num();
    delete_messages_until_sequence_num(
        &aws_clients.sqs_client,
        &config.requests_queue_url,
        sync_result.my_state.next_sns_sequence_num,
        max_sqs_sequence_num,
        config.sqs_sync_long_poll_seconds,
    )
    .await?;

    Ok(())
}

/// Build `HawkArgs` from server config.
fn build_hawk_args(config: &Config) -> Result<(HawkArgs, Vec<String>, Vec<String>)> {
    let server_coord_config = config.server_coordination.clone().unwrap();

    let node_inbound_addresses: Vec<String> = server_coord_config
        .node_hostnames
        .iter()
        .zip(config.service_ports.iter())
        .map(|(host, port)| format!("{}:{}", host, port))
        .collect();

    let node_outbound_addresses: Vec<String> = server_coord_config
        .node_hostnames
        .iter()
        .zip(config.service_outbound_ports.iter())
        .map(|(host, port)| format!("{}:{}", host, port))
        .collect();

    let hawk_args = HawkArgs {
        party_index: config.party_id,
        addresses: node_inbound_addresses.clone(),
        outbound_addrs: node_outbound_addresses.clone(),
        request_parallelism: config.hawk_request_parallelism,
        connection_parallelism: config.hawk_connection_parallelism,
        hnsw_param_ef_constr: config.hnsw_param_ef_constr,
        hnsw_param_m: config.hnsw_param_m,
        hnsw_param_ef_search: config.hnsw_param_ef_search,
        hnsw_param_ef_search_layers_override: config.hnsw_param_ef_search_layers_override.clone(),
        hnsw_param_ef_supermatch: config.hnsw_param_ef_supermatch,
        hnsw_param_ef_saturation_margin: config.hnsw_param_ef_saturation_margin,
        hnsw_layer_density: config.hnsw_layer_density,
        hnsw_min_layer_search_batch_size: config.hnsw_min_layer_search_batch_size,
        hnsw_prf_key: config.hawk_prf_key,
        disable_persistence: config.disable_persistence,
        return_partial_results: config.return_partial_results,
        full_scan_side: config.full_scan_side,
        hnsw_disable_memory_persistence: config.hnsw_disable_memory_persistence,
        tls: config.tls.clone(),
        numa: config.hawk_numa,
    };

    Ok((hawk_args, node_inbound_addresses, node_outbound_addresses))
}

async fn promote_actor(
    config: &Config,
    workers: iris_mpc_cpu::execution::hawk_main::worker_pool_initializer::InitializedWorkers,
    shutdown: &Arc<ShutdownHandler>,
) -> Result<HawkActor> {
    let (args, _, _) = build_hawk_args(config)?;
    let network =
        build_hawk_network_handle(&args, shutdown.get_network_cancellation_token()).await?;
    Ok(HawkActor::new_linear_scan(
        args,
        network,
        workers,
        [GraphMem::new(), GraphMem::new()],
    ))
}

async fn serving_processes(
    config: &ampc_server_utils::config::ServerCoordinationConfig,
    own: &str,
    verified: &std::collections::HashSet<String>,
) -> Result<[Uuid; 3]> {
    let responses =
        ampc_server_utils::server_coordination::try_get_endpoint_other_nodes(config, "health")
            .await?;
    eyre::ensure!(
        responses.len() == 2 && verified.len() == 2,
        "incomplete serving health cohort"
    );
    let mut processes = [Uuid::nil(); 3];
    processes[config.party_id] = Uuid::parse_str(own)?;
    for (party, (status, body)) in (0..3)
        .filter(|party| *party != config.party_id)
        .zip(responses)
    {
        eyre::ensure!(status.is_success(), "serving health probe failed");
        let probe: ampc_server_utils::server_coordination::ReadyProbeResponse =
            serde_json::from_slice(&body)?;
        eyre::ensure!(
            !probe.shutting_down && verified.contains(&probe.uuid),
            "serving process changed after startup verification"
        );
        processes[party] = Uuid::parse_str(&probe.uuid)?;
    }
    eyre::ensure!(
        processes[0] != processes[1]
            && processes[0] != processes[2]
            && processes[1] != processes[2],
        "serving identities are not distinct"
    );
    Ok(processes)
}

/// Build the iris-loading initializer per config, run the iris and
/// graph loads in parallel (graph from S3 checkpoint when present,
/// else from PG), then assemble a fully-loaded `HawkActor`.
#[allow(clippy::too_many_arguments)]
async fn init_hawk_actor(
    config: &Config,
    s3_client: &Client,
    checkpoint_bucket: &str,
    iris_store: &Store,
    graph_store: &GraphPg<Aby3Store<HawkOps>>,
    shutdown_handler: &Arc<ShutdownHandler>,
    search_mode: HawkSearchMode,
) -> Result<HawkActor> {
    let (hawk_args, inbound, outbound) = build_hawk_args(config)?;

    tracing::info!(
        "Initializing HawkActor with args: party_index: {}, inbound addresses: {:?}, outbound addresses: {:?}",
        hawk_args.party_index,
        inbound,
        outbound,
    );
    tracing::info!("⚓️ ANCHOR: Load the database");

    if config.fake_db_size > 0 {
        bail!(
            "fake_db_size is no longer supported in Hawk main; \
             set SMPC__FAKE_DB_SIZE=0"
        );
    }

    let parallelism = match search_mode {
        HawkSearchMode::Hnsw => config.cpu_database.as_ref(),
        HawkSearchMode::LinearScan => config.database.as_ref(),
    }
    .ok_or_else(|| eyre!("Missing database config"))?
    .load_parallelism;
    let store_len = iris_store.count_irises().await?;
    tracing::info!(
        "Initialize iris db: Loading from DB (parallelism: {})",
        parallelism,
    );
    // Exact-scan pools store irises in the mixed-plane layout on CPUs with
    // the UMMLA kernel; HNSW pools keep plain ArcIris values.
    let resident_layout = HawkActor::resident_layout_for(search_mode);
    let initializer: Box<dyn WorkerPoolInitializer> = Box::new(
        LocalWorkerPoolInitializer::new_load_from_db(
            hawk_args.party_index,
            HAWK_DISTANCE_MODE,
            hawk_args.numa,
            DbLoadParams {
                store: iris_store.clone(),
                config: Arc::new(config.clone()),
                max_serial_id: store_len,
                parallelism,
                s3_max_serial_id: None,
                shutdown_handler: Arc::clone(shutdown_handler),
                resident_side: (search_mode == HawkSearchMode::LinearScan).then_some(match config
                    .full_scan_side
                {
                    ampc_anon_stats::types::Eye::Left => 0,
                    ampc_anon_stats::types::Eye::Right => 1,
                }),
            },
        )
        .with_resident_layout(resident_layout),
    );

    let now = Instant::now();
    let ct = shutdown_handler.get_network_cancellation_token();
    let mut networking = build_hawk_network_handle(&hawk_args, ct).await?;

    let graph_load_future = async move {
        if search_mode == HawkSearchMode::LinearScan {
            tracing::info!("Linear scan does not require an HNSW checkpoint");
            return Ok(([GraphMem::new(), GraphMem::new()], networking));
        }

        // Install the graph via the WAL-based consensus checkpoint protocol.
        // Falls back to an empty graph when no checkpoint row exists yet
        // (fresh deployment or pre-checkpoint migration path).
        let graph_target = [
            Arc::new(RwLock::new(GraphMem::new())),
            Arc::new(RwLock::new(GraphMem::new())),
        ];
        let r = match restart_from_checkpoint(
            graph_store,
            s3_client,
            checkpoint_bucket.to_string(),
            &mut networking,
            graph_target.clone(),
            PEER_ROUND_TIMEOUT,
            CHECKPOINT_WINDOW,
        )
        .await?
        {
            RestartOutcome::Installed { height } => {
                // Validate checkpoint vs Iris DB consistency
                let db_count = iris_store.count_irises().await?;
                if height as usize != db_count {
                    tracing::warn!(
                        "Graph checkpoint last_indexed_iris_id={} differs from iris_db count={}. Shadow mode may produce mismatches.",
                        height, db_count
                    );
                }
                graph_target.map(|arc| {
                    Arc::try_unwrap(arc)
                        .expect("graph Arc has exactly one owner after restart")
                        .into_inner()
                })
            }
            RestartOutcome::NoCheckpoint => {
                let db_count = iris_store.count_irises().await?;
                if db_count != 0 {
                    tracing::warn!(
                        "Graph checkpoint was not found but iris store contains {db_count} entries"
                    );
                }
                tracing::info!("no checkpoint found, starting with empty graph");
                [GraphMem::new(), GraphMem::new()]
            }
            RestartOutcome::PeerBehindBase { freeze, base } => {
                return Err(eyre!(
                    "restart_from_checkpoint: peer behind base (freeze={freeze}, base={base})"
                ));
            }
            RestartOutcome::NoCommonBase => {
                return Err(eyre!(
                    "restart_from_checkpoint: no checkpoint common to all peers"
                ));
            }
        };
        Ok((r, networking))
    };

    let (initialized, (graph, networking)) =
        tokio::try_join!(initializer.initialize(), graph_load_future)?;
    tracing::info!(
        "Loaded both iris and graph DBs into memory in {:?}",
        now.elapsed()
    );

    Ok(match search_mode {
        HawkSearchMode::Hnsw => HawkActor::new(hawk_args, networking, initialized, graph),
        HawkSearchMode::LinearScan => {
            HawkActor::new_linear_scan(hawk_args, networking, initialized, graph)
        }
    })
}

/// Spawns thread responsible for communicating back results from batch query processing.
struct ResultsPersistence {
    iris_store: Store,
    graph_store: GraphPg<Aby3Store<HawkOps>>,
    search_mode: HawkSearchMode,
    worker_pools: BothEyes<Arc<dyn IrisWorkerPool>>,
    candidate_started: Option<Instant>,
}

async fn start_results_thread(
    config: &Config,
    persistence: ResultsPersistence,
    aws_clients: &AwsClients,
    task_monitor: &mut TaskMonitor,
    shutdown_handler: &Arc<ShutdownHandler>,
    sns_attributes_maps: SnsAttributesMaps,
    drain: Option<Arc<drain::Drain>>,
) -> Result<Sender<(BatchTimings, ServerJobResult)>> {
    let (tx, mut rx) = mpsc::channel::<(BatchTimings, ServerJobResult)>(32); // TODO: pick some buffer value
    let sns_client_bg = aws_clients.sns_client.clone();
    let config_bg = config.clone();
    let ResultsPersistence {
        iris_store: store_bg,
        graph_store,
        search_mode,
        worker_pools,
        mut candidate_started,
    } = persistence;
    let shutdown_handler_bg = Arc::clone(shutdown_handler);
    let party_id = config.party_id;
    let _result_sender_abort = task_monitor.spawn(async move {
        while let Some((batch_timings, job_result)) = rx.recv().await {
            let has_requests = !job_result.request_ids.is_empty()
                || !job_result.deleted_ids.is_empty()
                || !job_result.identity_update_request_ids.is_empty();
            let publication = drain::Publication {
                batch_id: batch_timings.batch_id,
                batch_sha256: batch_timings.batch_hash.clone(),
            };
            if let Err(e) = process_job_result(
                job_result,
                batch_timings,
                party_id,
                &store_bg,
                &graph_store,
                &worker_pools,
                &sns_client_bg,
                &config_bg,
                search_mode,
                &sns_attributes_maps.uniqueness_result_attributes,
                &sns_attributes_maps.reauth_result_attributes,
                &sns_attributes_maps.identity_deletion_result_attributes,
                &sns_attributes_maps.reset_check_result_attributes,
                &sns_attributes_maps.reset_update_result_attributes,
                &sns_attributes_maps.recovery_check_result_attributes,
                &sns_attributes_maps.recovery_update_result_attributes,
                &shutdown_handler_bg,
            )
            .await
            {
                tracing::error!("Error processing job result: {:?}", e);
                if let Some(drain) = &drain {
                    if drain.requested() {
                        drain.fail("result persistence or SNS publication failed");
                        drain.request();
                        std::future::pending::<()>().await;
                    }
                }
                exit(1);
            }
            if let Some(started) = candidate_started.take_if(|_| has_requests) {
                tracing::info!(
                    party_id,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "candidate_handoff_to_first_publication"
                );
            }
            if let Some(drain) = &drain {
                drain.result_sent(publication);
            }
        }

        Ok(())
    });

    Ok(tx)
}

/// Runs main processing loop in this thread.  Batches of requests are read
/// from the SQS input queue, and are passed to a `HawkHandle` processer task,
/// which distributes tasks among different threads and gRPC network sessions
/// to execute appropriate computations via MPC.  Once a batch is processed,
/// the results are passed to the results processing thread to be finalized
/// and communicated out.
#[allow(clippy::too_many_arguments)]
async fn run_main_server_loop(
    config: &Config,
    iris_store: &Store,
    aws_clients: &AwsClients,
    shares_encryption_key_pair: Arc<SharesEncryptionKeyPairs>,
    mut task_monitor: TaskMonitor,
    shutdown_handler: &Arc<ShutdownHandler>,
    mut hawk_handle: HawkHandle,
    tx_results: Sender<(BatchTimings, ServerJobResult)>,
    current_batch_id_atomic: Arc<AtomicU64>,
    batch_sync_shared_state: Arc<tokio::sync::Mutex<BatchSyncSharedState>>,
    drain: Option<Arc<drain::Drain>>,
    rollout: &rollout::Rollout,
) -> Result<()> {
    // --------------------------------------------------------------------------
    // ANCHOR: Start the main loop
    // --------------------------------------------------------------------------
    tracing::info!("⚓️ ANCHOR: Start the main loop");

    let party_id = config.party_id;

    let processing_timeout = Duration::from_secs(config.processing_timeout_secs);
    let uniqueness_error_result_attribute =
        create_message_type_attribute_map(UNIQUENESS_MESSAGE_TYPE);
    let reauth_error_result_attribute = create_message_type_attribute_map(REAUTH_MESSAGE_TYPE);
    let reset_check_error_result_attributes =
        create_message_type_attribute_map(RESET_CHECK_MESSAGE_TYPE);
    let recovery_check_error_result_attributes =
        create_message_type_attribute_map(RECOVERY_CHECK_MESSAGE_TYPE);
    let identity_deletion_error_result_attributes =
        create_message_type_attribute_map(IDENTITY_DELETION_MESSAGE_TYPE);
    let reset_update_error_result_attributes =
        create_message_type_attribute_map(RESET_UPDATE_MESSAGE_TYPE);
    let recovery_update_error_result_attributes =
        create_message_type_attribute_map(RECOVERY_UPDATE_MESSAGE_TYPE);
    let res: Result<()> = async {
        // This batch can consist of N sets of iris_share + mask
        // It also includes a vector of request ids, mapping to the sets above
        if config.db_backed_ingest {
            spawn_db_backed_ingest_task(
                &mut task_monitor,
                aws_clients.sqs_client.clone(),
                config.clone(),
                iris_store.clone(),
                shutdown_handler.clone(),
                drain.clone(),
            );
        }

        // The first batch has ID 1: the initial batch sync state uses 0, which
        // we consider to be invalid. Set it before starting the receiver, which
        // reads it right away; otherwise parties can start on different batch
        // IDs and time out waiting for each other.
        current_batch_id_atomic.fetch_add(1, Ordering::SeqCst);
        let (mut batch_stream, sem) = receive_batch_stream(
            party_id,
            aws_clients.sqs_client.clone(),
            aws_clients.sns_client.clone(),
            aws_clients.shares_s3_client.clone(),
            config.clone(),
            shares_encryption_key_pair.clone(),
            shutdown_handler.clone(),
            uniqueness_error_result_attribute.clone(),
            reauth_error_result_attribute.clone(),
            reset_check_error_result_attributes.clone(),
            recovery_check_error_result_attributes.clone(),
            identity_deletion_error_result_attributes.clone(),
            reset_update_error_result_attributes.clone(),
            recovery_update_error_result_attributes.clone(),
            current_batch_id_atomic.clone(),
            iris_store.clone(),
            batch_sync_shared_state.clone(),
            drain.clone(),
        );
        rollout.start_serving(drain.clone());

        loop {
            let now = Instant::now();

            let mut batch = match batch_stream.recv().await {
                Some(Ok(None)) | None => {
                    tracing::info!("No more batches to process, exiting main loop");
                    return Ok(());
                }
                Some(Err(e)) => {
                    return Err(e.into());
                }
                Some(Ok(Some(batch))) => batch,
            };
            tracing::info!("SNS message IDs: {:?}", batch.sns_message_ids);

            let batch_hash = batch.agreement_hash();
            let batch_valid_entries = batch.valid_entries.clone();
            *CURRENT_BATCH_SHA
                .lock()
                .expect("Failed to lock CURRENT_BATCH_SHA") = batch_hash;

            *CURRENT_BATCH_VALID_ENTRIES
                .lock()
                .expect("Failed to lock CURRENT_VALID_ENTRIES") = batch_valid_entries.clone();

            tracing::info!("Current batch hash: {}", hex::encode(&batch_hash[0..4]));

            // Retry batch sync entries indefinitely. The external
            // get_batch_sync_entries() has a hardcoded 20s timeout per attempt.
            // Under heavy batch load, cross-party skew can exceed 20s when
            // persist_modification is blocked by the modifications table lock.
            // Retrying instead of crashing lets us keep processing.
            let sync_start = Instant::now();
            let mut sync_attempts = 0u32;
            loop {
                if shutdown_handler.is_shutting_down() {
                    tracing::info!("Shutdown requested during batch sync retry, exiting");
                    return Ok(());
                }
                sync_attempts += 1;
                match batch.sync_batch_entries(config).await {
                    Ok(()) => break,
                    Err(e) => {
                        tracing::warn!(
                            "Batch sync entries attempt {} failed after {:.1}s: {:?}. Retrying...",
                            sync_attempts,
                            sync_start.elapsed().as_secs_f64(),
                            e
                        );
                    }
                }
            }
            let sync_elapsed = sync_start.elapsed().as_secs_f64();
            if sync_attempts > 1 {
                tracing::warn!(
                    "Batch sync entries succeeded after {} attempts ({:.1}s)",
                    sync_attempts,
                    sync_elapsed
                );
            }
            metrics::histogram!("batch_sync_entries_duration").record(sync_elapsed);
            metrics::histogram!("batch_sync_entries_retries").record((sync_attempts - 1) as f64);
            batch.retain_valid_entries();

            // Batch receive wait (poll + sync), tracked separately from compute.
            let batch_wait = now.elapsed();

            // start trace span - with single TraceId and single ParentTraceID
            tracing::info!(
                "Received batch in {:.1}s ({} queries, sync {:.1}s/{} attempt{})",
                batch_wait.as_secs_f64(),
                batch.request_types.len(),
                sync_elapsed,
                sync_attempts,
                if sync_attempts != 1 { "s" } else { "" },
            );

            metrics::histogram!("receive_batch_duration").record(batch_wait.as_secs_f64());
            metrics::gauge!("batch_size").set(batch.request_types.len() as f64);

            tracing::info!("Started processing {} shares", batch.metadata.len());
            // Per-share trace-id mappings kept at debug for DD trace correlation.
            for tracing_payload in batch.metadata.iter() {
                tracing::debug!(
                    node_id = tracing_payload.node_id,
                    dd.trace_id = tracing_payload.trace_id,
                    dd.span_id = tracing_payload.span_id,
                    "Started processing share",
                );
            }

            task_monitor.check_tasks();

            // we are done with the batch sync, so we can release the semaphore permit
            // This will allow the next batch to be received
            let processing_batch_id = current_batch_id_atomic.load(Ordering::SeqCst);
            current_batch_id_atomic.fetch_add(1, Ordering::SeqCst);
            sem.add_permits(1);

            // Optionally start per-batch pprof guard just before compute begins
            let mut pprof_guard = None;
            let pprof_freq = config.pprof_frequency.clamp(1, 1000);
            let pprof_start = Instant::now();
            if config.enable_pprof_per_batch {
                match ProfilerGuardBuilder::default().frequency(pprof_freq).build() {
                    Ok(g) => pprof_guard = Some(g),
                    Err(e) => tracing::warn!("pprof per-batch guard init failed: {:?}", e),
                }
            }

            let result_future = hawk_handle.submit_batch_query(batch.clone());

            // await the result
            let result = timeout(processing_timeout, result_future.await)
                .await
                .map_err(|e| eyre!("HawkActor processing timeout: {:?}", e))??;
            let batch_timings = BatchTimings {
                batch_id: processing_batch_id,
                batch_hash: hex::encode(batch_hash),
                receive_ms: batch_wait.as_millis(),
                compute_ms: pprof_start.elapsed().as_millis(),
            };
            shutdown_handler.increment_batches_pending_completion();
            if let Some(drain) = &drain { drain.result_started(); }
            if let Err(error) = tx_results.send((batch_timings, result)).await {
                shutdown_handler.decrement_batches_pending_completion();
                if let Some(drain) = &drain { drain.result_send_failed(); }
                return Err(error.into());
            }

            // If enabled, stop pprof and upload artifacts tagged with batch info
            if let Some(guard) = pprof_guard.take() {
                let dur_secs = pprof_start.elapsed().as_secs();
                let ts = Utc::now().format("%Y-%m-%dT%H-%M-%SZ");
                let party = format!("party{}", config.party_id);
                let s3 = aws_clients.s3_client.clone();
                let bucket = config.pprof_s3_bucket.clone();
                let prefix = config.pprof_prefix.clone();
                let run_id = config
                    .pprof_run_id
                    .clone()
                    .unwrap_or_else(|| Utc::now().format("run-%Y%m%dT%H%M%SZ").to_string());
                let hash_prefix = hex::encode(&batch_hash[0..4]);

                let report_result = guard.report().build();
                match report_result {
                    Ok(report) => {
                        if !config.pprof_profile_only {
                            let mut svg = Vec::new();
                            if let Err(e) = report.flamegraph(&mut svg) {
                                tracing::warn!("pprof per-batch flamegraph error: {:?}", e);
                            } else {
                                let key = format!(
                                    "{}/{}/{}/per-batch/{}_batch-{}_dur{}s_freq{}Hz.flame.svg",
                                    prefix, run_id, party, ts, hash_prefix, dur_secs, pprof_freq
                                );
                                let _ = upload_file_to_s3(&bucket, &key, s3.clone(), &svg).await;
                            }
                        }
                        if !config.pprof_flame_only {
                            match report.pprof() {
                                Ok(profile) => {
                                    let mut buf = Vec::new();
                                    if let Err(e) = profile.encode(&mut buf) {
                                        tracing::warn!(
                                            "pprof per-batch protobuf encode error: {:?}",
                                            e
                                        );
                                    } else {
                                        let key = format!(
                                            "{}/{}/{}/per-batch/{}_batch-{}_dur{}s_freq{}Hz.profile.pprof",
                                            prefix, run_id, party, ts, hash_prefix, dur_secs, pprof_freq
                                        );
                                        let _ =
                                            upload_file_to_s3(&bucket, &key, s3.clone(), &buf).await;
                                    }
                                }
                                Err(e) => tracing::warn!(
                                    "pprof per-batch protobuf report error: {:?}",
                                    e
                                ),
                            }
                        }
                    }
                    Err(e) => tracing::warn!("pprof per-batch report build failed: {:?}", e),
                }
            }

            // wrap up tracing span context
        }
    }
    .await;

    if res.is_err() {
        rollout.set_phase(rollout::Phase::Failed);
    }
    if let Some(drain) = &drain {
        if let Err(error) = &res {
            if drain.requested() {
                tracing::error!(?error, "CPU cell processing failed");
                drain.fail("batch receive or processing failed");
                drain.request();
            }
        }
        if drain.requested() {
            let mut completion_persisted = false;
            while !shutdown_handler.is_shutting_down() {
                task_monitor.check_tasks();
                if drain.ready_to_report() {
                    let proof = tokio::time::timeout(drain.remaining_budget(), async {
                        iris_store.reset_unpersisted_ingested_claims().await?;
                        let watermark = iris_store
                            .drain_completed_ingested_sequence_number()
                            .await?;
                        Ok::<_, Report>(drain::Report {
                            watermark,
                            last_publication: drain.last_publication(),
                        })
                    })
                    .await
                    .map_err(|error| {
                        eyre!("drain completed-watermark check deadline exceeded: {error}")
                    })
                    .and_then(|result| result);
                    match proof {
                        Ok(report) => drain.publish_report(report),
                        Err(error) => {
                            tracing::error!(?error, "Cannot establish drain completed watermark");
                            drain.fail(
                                "cannot establish completed watermark without unresolved requests",
                            );
                        }
                    }
                }
                if !completion_persisted && drain.status().phase == drain::Phase::Paused {
                    if let Err(error) = drain.persist_completion().await {
                        drain.fail("cannot persist completed handoff drain");
                        return Err(error.wrap_err("persist agreed CPU drain completion"));
                    }
                    completion_persisted = true;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            return Ok(());
        }
    }
    match res {
        Ok(_) => {
            tracing::info!(
                "Main loop exited normally. Waiting for last batch results to be processed before \
                 shutting down..."
            );

            let _ = shutdown_handler.wait_for_pending_batches_completion().await;
        }
        Err(e) => {
            tracing::error!("HawkActor processing error: {:?}", e);
            // drop actor handle to initiate shutdown
            drop(hawk_handle);

            // Clean up server tasks, then wait for them to finish
            task_monitor.abort_all();
            tokio::time::sleep(Duration::from_secs(5)).await;

            // Check for background task hangs and shutdown panics
            task_monitor.check_tasks_finished();
        }
    }
    Ok(())
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires CPU_CELL_TEST_DATABASE_URL pointing to disposable PostgreSQL"]
    async fn startup_handoff_denial_precedes_operational_effects() -> Result<()> {
        use sqlx::Executor;
        let url = std::env::var("CPU_CELL_TEST_DATABASE_URL")?;
        let mut config: Config = serde_json::from_value(serde_json::json!({
            "schema_name": format!("startup_{}", Uuid::new_v4().simple()),
            "max_batch_size": 1, "disable_persistence": false,
            "full_scan_side_switching_enabled": false, "enable_s3_importer": false,
            "hawk_numa": false, "luc_enabled": true, "luc_lookback_records": 10,
            "db_backed_ingest": true, "enable_modifications_sync": true,
            "database": {"url": url, "load_parallelism": 2},
            "cpu_cell": {"deployment_id": Uuid::new_v4().to_string()}
        }))?;
        let schema = config.get_gpu_db_schema();
        let client = PostgresClient::new(&url, &schema, AccessMode::ReadWrite).await?;
        run_migrations(&client.pool, false).await?;
        let admin = client.pool;
        assert!(
            initialize_handoff(&config, HawkSearchMode::LinearScan, &admin)
                .await?
                .is_some()
        );
        prepare_stores(&config, HawkSearchMode::LinearScan).await?;
        let identity = config.cpu_cell.take();
        assert!(
            initialize_handoff(&config, HawkSearchMode::LinearScan, &admin)
                .await?
                .is_none()
        );
        prepare_stores(&config, HawkSearchMode::LinearScan).await?;
        config.cpu_cell = identity;
        let handoffs = CpuCellHandoffs::new(admin.clone(), &schema)?;
        let id = Uuid::new_v4();
        let source = Uuid::parse_str(&config.cpu_cell.as_ref().unwrap().deployment_id)?;
        let destination = Uuid::new_v4();
        let process = Uuid::new_v4();
        handoffs.request(id, source, destination).await?;
        handoffs.record_drain_start(id, source, process).await?;
        let tables_before: i64 = sqlx::query_scalar("SELECT count(*) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relkind='r'").bind(&schema).fetch_one(&admin).await?;
        for mode in [StartupMode::Active, StartupMode::Candidate] {
            config.startup_mode = mode;
            let error = linear_scan_server_main(config.clone()).await.unwrap_err();
            assert!(
                format!("{error:?}").contains("cannot start in this handoff phase"),
                "{error:?}"
            );
        }
        let report = serde_json::json!({"watermark": null, "last_publication": null});
        handoffs
            .record_drain_completion(id, source, process, &report)
            .await?;
        handoffs.activate(id, destination, &report).await?;
        config.startup_mode = StartupMode::Active;
        config.cpu_cell.as_mut().unwrap().deployment_id = destination.to_string();
        assert!(
            initialize_handoff(&config, HawkSearchMode::LinearScan, &admin)
                .await?
                .is_some()
        );
        config.cpu_cell = None;
        let error = linear_scan_server_main(config).await.unwrap_err();
        assert!(error
            .to_string()
            .contains("requires cpu_cell configuration"));
        let tables: i64 = sqlx::query_scalar("SELECT count(*) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relkind='r'").bind(&schema).fetch_one(&admin).await?;
        assert_eq!(
            tables, tables_before,
            "startup denial must not change canonical tables"
        );
        admin
            .execute(format!("DROP SCHEMA {schema} CASCADE").as_str())
            .await?;
        admin.close().await;
        Ok(())
    }

    #[test]
    fn linear_scan_requires_persistence() {
        assert!(validate_persistence_enabled(false, HawkSearchMode::LinearScan).is_ok());
        assert!(validate_persistence_enabled(true, HawkSearchMode::Hnsw).is_ok());
        assert!(validate_persistence_enabled(true, HawkSearchMode::LinearScan).is_err());
    }

    #[test]
    fn linear_scan_rejects_full_scan_side_switching() {
        assert!(validate_full_scan_side_switching(false, HawkSearchMode::LinearScan).is_ok());
        assert!(validate_full_scan_side_switching(true, HawkSearchMode::Hnsw).is_ok());

        let error = validate_full_scan_side_switching(true, HawkSearchMode::LinearScan)
            .expect_err("linear scan must reject side switching");
        assert!(error
            .to_string()
            .contains("SMPC__FULL_SCAN_SIDE_SWITCHING_ENABLED=false"));
    }

    #[test]
    fn quantum_box_region_requires_flag_enabled() {
        let mut config: Config = serde_json::from_str("{}").unwrap();
        assert!(validate_quantum_box_config(&config).is_ok());

        config.quantum_box_private_key_region = Some("eu-central-1".to_owned());
        let error = validate_quantum_box_config(&config)
            .expect_err("region override without enabled flag must be rejected");
        assert!(error
            .to_string()
            .contains("SMPC__QUANTUM_BOX_DECRYPTION_ENABLED"));

        config.quantum_box_decryption_enabled = true;
        assert!(validate_quantum_box_config(&config).is_ok());
    }
}
