# Iris recovery metadata check

Build with `cargo build --locked --release -p iris-mpc-recovery`. Use the same binary
and a fresh agreed run ID for each comparison. Fence writers and confirm each
restore target independently. Each inspection uses its own read-only, repeatable
read transaction. Live writes between samples can cause mismatches.

## Record a recovery point

Before a planned restore, inspect all three fenced source databases. Give the
checkpoint a unique run ID. Each operator sets `DATABASE_URL` locally for PostgreSQL
using a read-only role and the site's TLS settings. Use the local credential
provider or `PGPASSWORD` for authentication. For example, party 0 runs

```sh
iris-mpc-recovery inspect --run-id frozen-1 --party 0 --schema SMPC_stage_0 > frozen0.json
```

Exchange only successful reports over an authenticated channel. The coordinator
checks each sender and runs offline

```sh
iris-mpc-recovery compare --run-id frozen-1 frozen0.json frozen1.json frozen2.json
```

A nonzero exit means stop and investigate. Compare requires parties 0, 1 and 2,
a populated ingestion checkpoint, matching ordered gallery IDs and versions,
matching metadata for the newest 1,024 modifications, matching unfinished IDs,
zero pending ingestion and no unfinished modifications in that sample.
Review older unfinished rows against the pre-restore baseline. The sample size
is independent of the service replay configuration.

Reconcile the agreed point with independently retained application records,
including accepted enrollments, updates and deletions. Retain the three matching
reports with the fleet, backup references, UTC time, run ID and operator approvals
outside the restore path. Reports are unsigned. Protect their provenance and
integrity separately.

## Check a restore

Inspect the restored databases with a fresh run ID and new output files.
Obtain the expected run ID from the approved recovery record. Use any one of
the three previously matched reports as the reference.

```sh
iris-mpc-recovery inspect --run-id rehearsal-1 --party 0 --schema SMPC_stage_0 > party0.json
# Collect party1.json and party2.json from their operators before proceeding.
iris-mpc-recovery verify --run-id rehearsal-1 --baseline-run-id frozen-1 \
  --baseline frozen0.json party0.json party1.json party2.json
```

`verify` checks agreement first, then requires an exact match against the
reference. `compare` alone can pass when every party rolls back together.
Stop if the independent record is missing or the check fails. Never derive
the reference from the restored state. To use an earlier point, document the
lost operations and their disposition, obtain approval from all parties and
the service owner, and select the retained report and run ID for that point.

Inspection streams the full gallery and scans the modification journal. Allow
five minutes per statement and ten minutes overall. Matching metadata cannot
prove share integrity, complete operation history outside the sample, operator
approval or result delivery. Reconcile external receipts and deletions, check
downstream publications and run synthetic canaries before reopening writes.
