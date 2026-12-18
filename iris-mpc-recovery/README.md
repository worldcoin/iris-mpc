# Iris recovery metadata check

Build with `cargo build --locked --release -p iris-mpc-recovery`. Use the same binary
and a fresh agreed run ID for each comparison. Fence writers and confirm each
restore target independently. Each inspection uses its own read-only, repeatable
read transaction. Live writes between samples can cause mismatches.

Each operator sets `DATABASE_URL` locally for the restored PostgreSQL database
using a read-only role and the site's TLS settings. Use the local credential
provider or `PGPASSWORD` for authentication. For example, party 0 runs

```sh
iris-mpc-recovery inspect --run-id rehearsal-1 --party 0 --schema SMPC_stage_0 > party0.json
```

Exchange only successful reports over an authenticated channel. The coordinator
checks each sender and runs offline

```sh
iris-mpc-recovery compare --run-id rehearsal-1 party0.json party1.json party2.json
```

A nonzero exit means stop and investigate. Compare requires parties 0, 1 and 2,
a populated ingestion checkpoint, matching ordered gallery IDs and versions,
matching metadata for the newest 1,024 modifications, matching unfinished IDs,
zero pending ingestion and no unfinished modifications in that sample.
Review older unfinished rows against the pre-restore baseline. The sample size
is independent of the service replay configuration.

Inspection streams the full gallery and scans the modification journal. Allow
five minutes per statement and ten minutes overall. A match cannot establish
share integrity, detect a common rollback or prove result delivery. Check the
expected operation history, downstream publications and synthetic canaries
before reopening writes.
