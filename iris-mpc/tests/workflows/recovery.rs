use crate::utils::{
    configs::make_hawk_config,
    cpu_node::CpuNodes,
    runner::{CpuTestContext, TestRun},
    wait_conditions::wait_for_hawk_failure,
};
use std::time::Duration;

#[derive(Default)]
pub struct DivergentGallery {
    nodes: Option<CpuNodes>,
}

impl TestRun for DivergentGallery {
    async fn setup(&mut self, ctx: &CpuTestContext) -> eyre::Result<()> {
        let nodes = CpuNodes::new_clean(&ctx.configs, ctx.s3_client.clone()).await?;
        nodes
            .init_iris_shares(2, &ctx.make_aws_client().await?)
            .await?;
        // Leave the journals identical so only the actor's state check catches the gap.
        for node in &nodes.0 {
            let pool = &node.store.iris_store.pool;
            let checkpoint = if node.config.party_id == 2 {
                sqlx::query("DELETE FROM irises WHERE id = 2")
                    .execute(pool)
                    .await?;
                1
            } else {
                2
            };
            sqlx::query("INSERT INTO persistent_state(domain,key,value) VALUES ('db_ingest','completed_sequence_number',to_jsonb($1::text))")
                .bind(format!("{checkpoint:040}"))
                .execute(pool).await?;
        }
        self.nodes = Some(nodes);
        Ok(())
    }

    async fn exec(&mut self, ctx: &CpuTestContext) -> eyre::Result<()> {
        let mut tasks = tokio::task::JoinSet::new();
        for party in ctx.configs.iter() {
            let mut cfg = make_hawk_config(party, &ctx.configs, &ctx.env);
            cfg.full_scan_side_switching_enabled = false;
            cfg.max_db_size = 1024;
            cfg.hawk_request_parallelism = 2;
            cfg.db_backed_ingest = true;
            cfg.enable_modifications_sync = true;
            cfg.disable_persistence = false;
            cfg.hnsw_disable_memory_persistence = false;
            tasks.spawn(iris_mpc::server::linear_scan_server_main(cfg));
        }
        let error = wait_for_hawk_failure(&mut tasks, Duration::from_secs(45)).await?;
        tasks.shutdown().await;
        eyre::ensure!(
            error.contains("Party states have diverged"),
            "unexpected startup failure: {error}"
        );
        Ok(())
    }

    async fn exec_assert(&mut self, _: &CpuTestContext) -> eyre::Result<()> {
        let nodes = self.nodes.as_ref().unwrap();
        let checkpoint = nodes.0[2]
            .store
            .iris_store
            .completed_ingested_sequence_number()
            .await?;
        assert_eq!(checkpoint, Some(format!("{:040}", 1)));
        Ok(())
    }
}
