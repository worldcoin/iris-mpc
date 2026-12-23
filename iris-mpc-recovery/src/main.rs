use clap::Parser;
use eyre::{ensure, eyre, Result, WrapErr};
use futures::TryStreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sqlx::{Connection, PgConnection};
use std::{fs::File, io::Read, path::PathBuf, time::Duration};

/// Compare Iris recovery metadata while writers are fenced.
#[derive(Parser)]
enum Command {
    /// Read one party's restored database using DATABASE_URL.
    Inspect {
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=2))]
        party: u8,
        #[arg(long)]
        schema: String,
        #[arg(long)]
        run_id: String,
    },
    /// Check party agreement only. A common rollback will pass.
    Compare(Comparison),
    /// Check all parties against a separately retained report from the agreed point.
    Verify {
        #[command(flatten)]
        comparison: Comparison,
        #[arg(long)]
        baseline_run_id: String,
        #[arg(long)]
        baseline: PathBuf,
    },
}

#[derive(clap::Args)]
struct Comparison {
    #[arg(long)]
    run_id: String,
    #[arg(required = true, num_args = 3)]
    reports: Vec<PathBuf>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Report {
    version: u8,
    party: u8,
    run_id: String,
    checkpoint: String,
    pending: i64,
    gallery: Summary,
    recent: Summary,
    unfinished: Summary,
    recent_unfinished: i64,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Summary {
    count: u64,
    sha256: String,
}

// Hash one ordered, newline-delimited JSON array per row without buffering the gallery.
async fn summarize(db: &mut PgConnection, sql: &str) -> Result<Summary> {
    let mut rows = sqlx::query_scalar::<_, String>(sql).fetch(db);
    let mut hash = Sha256::new();
    let mut count = 0;
    while let Some(row) = rows.try_next().await? {
        hash.update(row.as_bytes());
        hash.update(b"\n");
        count += 1;
    }
    Ok(Summary {
        count,
        sha256: hex::encode(hash.finalize()),
    })
}

async fn inspect(party: u8, schema: &str, run_id: String) -> Result<Report> {
    validate_run_id(&run_id)?;
    ensure!(
        schema.starts_with("SMPC_")
            && schema.ends_with(&format!("_{party}"))
            && schema.len() <= 63
            && schema
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "expected an SMPC schema ending in the party number"
    );
    let url = std::env::var("DATABASE_URL").map_err(|_| eyre!("set DATABASE_URL locally"))?;
    let mut db = PgConnection::connect(&url)
        .await
        .map_err(|_| eyre!("database connection failed"))?;
    let mut tx = db.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        .execute(&mut *tx)
        .await?;
    sqlx::query("SET LOCAL lock_timeout = '2s'")
        .execute(&mut *tx)
        .await?;
    sqlx::query("SET LOCAL statement_timeout = '5min'")
        .execute(&mut *tx)
        .await?;
    sqlx::query(
        "SELECT set_config('search_path', 'pg_catalog,' || quote_ident($1) || ',pg_temp', true)",
    )
    .bind(schema)
    .execute(&mut *tx)
    .await?;
    let checkpoint = sqlx::query_scalar::<_,String>(
        "SELECT value #>> '{}' FROM persistent_state WHERE domain='db_ingest' AND key='completed_sequence_number' AND jsonb_typeof(value)='string'")
        .fetch_one(&mut *tx).await?;
    let pending =
        sqlx::query_scalar("SELECT count(*) FROM ingested_requests WHERE persisted_at IS NULL AND is_valid IS NOT FALSE")
            .fetch_one(&mut *tx)
            .await?;
    let gallery = summarize(
        &mut tx,
        "SELECT json_build_array(id, version_id)::text FROM irises ORDER BY id",
    )
    .await?;
    let recent = summarize(
        &mut tx,
        "SELECT json_build_array(id, serial_id, request_type, status, persisted)::text
         FROM modifications ORDER BY id DESC LIMIT 1024",
    )
    .await?;
    let recent_unfinished = sqlx::query_scalar(
        "SELECT count(*) FROM (SELECT status FROM modifications ORDER BY id DESC LIMIT 1024) m
         WHERE status IS DISTINCT FROM 'COMPLETED'",
    )
    .fetch_one(&mut *tx)
    .await?;
    let unfinished = summarize(
        &mut tx,
        "SELECT json_build_array(id)::text FROM modifications
         WHERE status IS DISTINCT FROM 'COMPLETED' ORDER BY id",
    )
    .await?;
    tx.rollback().await?;
    Ok(Report {
        version: 1,
        party,
        run_id,
        checkpoint,
        pending,
        gallery,
        recent,
        unfinished,
        recent_unfinished,
    })
}

impl Report {
    fn read(path: &std::path::Path) -> Result<Self> {
        let file = File::open(path).wrap_err_with(|| format!("cannot open {}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(8193).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 8192, "report too large");
        serde_json::from_slice(&bytes).map_err(|_| eyre!("invalid report in {}", path.display()))
    }

    fn validate(&self, run_id: &str) -> Result<()> {
        validate_run_id(run_id)?;
        ensure!(
            self.version == 1 && self.party <= 2 && self.run_id == run_id,
            "unexpected report version, party or run"
        );
        ensure!(
            self.checkpoint.len() == 40
                && self.checkpoint.bytes().all(|b| b.is_ascii_digit())
                && self.checkpoint.parse::<u128>().is_ok(),
            "invalid ingestion checkpoint"
        );
        for summary in [&self.gallery, &self.recent, &self.unfinished] {
            ensure!(
                summary.sha256.len() == 64 && summary.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid digest"
            );
        }
        ensure!(
            self.recent.count <= 1024
                && self.recent_unfinished >= 0
                && self.recent_unfinished as u64 <= self.recent.count.min(self.unfinished.count)
                && self.pending >= 0,
            "invalid report counts"
        );
        Ok(())
    }

    fn check_settled(&self, run_id: &str) -> Result<()> {
        self.validate(run_id)?;
        ensure!(
            self.pending == 0 && self.recent_unfinished == 0,
            "party {} has unresolved work",
            self.party
        );
        Ok(())
    }

    fn check_metadata(&self, expected: &Report) -> Result<()> {
        ensure!(
            self.checkpoint == expected.checkpoint,
            "ingestion checkpoint mismatch"
        );
        ensure!(self.gallery == expected.gallery, "gallery mismatch");
        ensure!(
            self.recent == expected.recent,
            "recent modifications mismatch"
        );
        ensure!(
            self.unfinished == expected.unfinished,
            "unfinished modifications mismatch"
        );
        Ok(())
    }
}

fn compare(run_id: &str, reports: &[Report]) -> Result<()> {
    let mut seen = [false; 3];
    for report in reports {
        report.check_settled(run_id)?;
        let party = report.party as usize;
        ensure!(!seen[party], "duplicate party {party}");
        seen[party] = true;
        report.check_metadata(&reports[0])?;
    }
    ensure!(seen == [true; 3], "missing party");
    Ok(())
}

fn verify_baseline(current: &Report, baseline_run_id: &str, baseline: &Report) -> Result<()> {
    ensure!(
        current.run_id != baseline_run_id,
        "baseline and recovery must use different run IDs"
    );
    baseline.check_settled(baseline_run_id)?;
    current.check_metadata(baseline)
}

fn validate_run_id(run_id: &str) -> Result<()> {
    ensure!(
        (1..=64).contains(&run_id.len())
            && run_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)),
        "invalid run ID"
    );
    Ok(())
}

impl Comparison {
    fn compare(&self) -> Result<Report> {
        let mut reports = self
            .reports
            .iter()
            .map(|path| Report::read(path))
            .collect::<Result<Vec<_>>>()?;
        compare(&self.run_id, &reports)?;
        Ok(reports.swap_remove(0))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    match Command::parse() {
        Command::Inspect {
            party,
            schema,
            run_id,
        } => {
            let report =
                tokio::time::timeout(Duration::from_secs(600), inspect(party, &schema, run_id))
                    .await??;
            report.validate(&report.run_id)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Compare(comparison) => {
            let report = comparison.compare()?;
            println!("Metadata matches across all three parties. Historical unfinished rows per party: {}. A common rollback can pass. Run verify against the agreed baseline.", report.unfinished.count);
        }
        Command::Verify {
            comparison,
            baseline_run_id,
            baseline,
        } => {
            let report = comparison.compare()?;
            let expected = Report::read(&baseline).wrap_err("cannot read recovery baseline")?;
            verify_baseline(&report, &baseline_run_id, &expected)
                .wrap_err("recovery baseline check failed")?;
            println!("All three parties match baseline {baseline_run_id}. Historical unfinished rows per party: {}. Verify operation history, publication and canaries separately.", report.unfinished.count);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reports() -> [Report; 3] {
        let summary = |count| Summary {
            count,
            sha256: "ab".repeat(32),
        };
        [0, 1, 2].map(|party| Report {
            version: 1,
            party,
            run_id: "drill".into(),
            checkpoint: format!("{:040}", 123),
            pending: 0,
            gallery: summary(7),
            recent: summary(1024),
            unfinished: summary(2),
            recent_unfinished: 0,
        })
    }

    #[test]
    fn accepts_matching_history_in_any_order() {
        let mut set = reports();
        set.reverse();
        compare("drill", &set).unwrap();
    }

    #[test]
    fn shared_rollback_requires_the_agreed_earlier_point() {
        let [mut baseline, ..] = reports();
        baseline.run_id = "frozen".into();
        let changes: &[fn(&mut Report)] = &[
            |r| r.checkpoint = format!("{:040}", 122),
            |r| r.gallery.count -= 1,
            |r| r.gallery.sha256 = "cd".repeat(32),
            |r| r.recent.sha256 = "cd".repeat(32),
            |r| r.unfinished.sha256 = "cd".repeat(32),
        ];
        for change in changes {
            let mut set = reports();
            set.iter_mut().for_each(change);
            compare("drill", &set).unwrap();
            assert!(verify_baseline(&set[0], "frozen", &baseline).is_err());

            let [mut earlier, ..] = reports();
            earlier.run_id = "earlier".into();
            change(&mut earlier);
            verify_baseline(&set[0], "earlier", &earlier).unwrap();
        }
    }

    #[test]
    fn requires_a_distinct_valid_settled_baseline_from_the_expected_run() {
        let [current, mut baseline, ..] = reports();
        assert!(verify_baseline(&current, "drill", &baseline).is_err());
        assert!(verify_baseline(&current, "frozen", &baseline).is_err());
        baseline.run_id = "frozen".into();
        verify_baseline(&current, "frozen", &baseline).unwrap();
        baseline.pending = 1;
        assert!(verify_baseline(&current, "frozen", &baseline).is_err());
        baseline.pending = 0;
        baseline.run_id.clear();
        assert!(verify_baseline(&current, "", &baseline).is_err());
    }

    #[test]
    fn verify_requires_both_baseline_arguments() {
        let args = [
            "iris-mpc-recovery",
            "verify",
            "--run-id",
            "drill",
            "0",
            "1",
            "2",
        ];
        let baseline = ["--baseline", "frozen.json"];
        let id = ["--baseline-run-id", "frozen"];
        assert!(Command::try_parse_from(args.into_iter().chain(id)).is_err());
        assert!(Command::try_parse_from(args.into_iter().chain(baseline)).is_err());
        Command::try_parse_from(args.into_iter().chain(baseline).chain(id)).unwrap();
    }

    #[test]
    fn requires_three_distinct_parties_from_this_run() {
        let mut set = reports();
        assert!(compare("other", &set).is_err());
        assert!(compare("drill", &set[..2]).is_err());
        for party in [0, 1, 3] {
            set[2].party = party;
            assert!(compare("drill", &set).is_err());
        }
    }

    #[test]
    fn rejects_skew_and_invalid_metadata() {
        let changes: &[fn(&mut Report)] = &[
            |r| r.gallery.sha256 = "cd".repeat(32),
            |r| r.recent.sha256 = "cd".repeat(32),
            |r| r.unfinished.count += 1,
            |r| r.checkpoint = format!("{:040}", 124),
            |r| r.version = 2,
        ];
        for change in changes {
            let mut set = reports();
            change(&mut set[1]);
            assert!(compare("drill", &set).is_err());
        }
    }

    #[test]
    fn agreeing_on_invalid_or_unsettled_state_is_insufficient() {
        let changes: &[fn(&mut Report)] = &[
            |r| r.pending = 1,
            |r| r.recent_unfinished = 1,
            |r| r.checkpoint = "9".repeat(40),
            |r| r.gallery.sha256.clear(),
        ];
        for change in changes {
            let mut set = reports();
            set.iter_mut().for_each(change);
            assert!(compare("drill", &set).is_err());
        }
    }
}
