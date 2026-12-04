# Warm CPU cell releases in stage

Each party uses the `iris-ampc-b` Deployment in namespace `iris-ampc` for
warm releases. Its name and selector stay fixed. A and B identify **logical slots**:
successive pod revisions alternate between the two fixed peer DNS names. The
retired `ampc-hnsw`, `ampc-hnsw-a`, and `ampc-hnsw-b` Deployments in the
old namespace stay at zero.

## Prepare one release PR

1. Confirm the previous rollout finished on all three parties and its old pods
   have terminated. Check the current logical slot and deployment UUID in the
   live pod template. The next slot must be free.
2. Update the three stage `values-iris-ampc-b.yaml` files together. Pin the
   image, flip `PEERS__SLOT` and the DNS init container's `CELL_SLOT`, and use
   that slot for coordination hostnames and metrics names. Keep the fixed A/B
   peer lists. Set the source status URLs (port 3000) and source deployment UUID
   to the current serving release. Generate one fresh destination UUID for the
   new rollout and use it in all three parties, even when reusing an image.
   Omit `SMPC__CPU_CELL__HANDOFF__ID` for candidates supporting the default.
   For an older warm-handoff image, explicitly set the handoff ID to that same
   fresh UUID. Keep the original IDs for any retry of an existing release.
3. Review the rendered pod templates, including inherited values, as a single
   rollout. Any warm pod-template change needs the opposite slot: a same-slot
   candidate would point the serving DNS name at its own pod during startup. Serialize releases through old-pod termination.

To render party 0 with the same values order as Argo:

```sh
party=0
base=deploy/stage
p="$base/ampc-hnsw-$party-stage"
helm template iris-ampc-b "$COMMON_APP_CHART" --namespace iris-ampc --skip-tests \
  --set replicaCount=1,serviceAccount.create=true,serviceAccount.name=iris-ampc \
  --set-string "environment=stage,cluster_name=ampc-hnsw-$party-stage,aws_region=eu-central-1" \
  -f "$base/common-values-ampc-hnsw.yaml" -f "$p/values-ampc-hnsw.yaml" \
  -f "$base/common-values-cpu-cell.yaml" -f "$p/values-iris-ampc-b.yaml"
```

## What happens after merge

Argo updates one Deployment per party. With one desired replica, one surge and
zero unavailable, Kubernetes creates the next pod alongside its predecessor.
The DNS init container upserts the candidate's own slot record. Capacity must
support both pods during preload. While any candidate waits for capacity or
preload, the source cohort can keep serving.

The existing three-party protocol drains the source, reconciles the candidates
and activates them. The candidate's `/startup` can succeed after preload.
Its `/ready` on port 3090 succeeds only after serving agreement. Each party's
Deployment controller then scales down its old ReplicaSet. The old DNS record
stays in place until that slot's next init container replaces it.

For stage verification, observe both ReplicaSets by pod-template hash. Check
the destination slot and `serving=true` on all three new pods, the disappearance
of old pods, peer DNS resolution and fresh and duplicate signup outcomes.
A pause after sealing requires forward recovery. Do not undo the Deployment
to the previous pod template. If termination is uncertain, fence the old
process before reusing its slot. See [CPU cell ownership and recovery](cpu-cell-ownership.md).

Common-app 2.7.4 sets the Deployment progress deadline to ten minutes. A slow
preload can therefore show `ProgressDeadlineExceeded` before the startup probe
budget expires. The controller continues the rollout when the pod becomes
available. Inspect scheduling, DNS init and candidate status to locate a stall.

## Stage handoff to the renamed Deployment

For the one-time stage migration, the candidate ran in the separate
`iris-ampc/iris-ampc-b` Deployment. The Deployment name stays fixed while logical slots continue to
alternate. Keep the existing A/B DNS endpoints for this handoff so the serving
cohort and the candidate agree on their peer lists.

1. Merge the dedicated `values-iris-ampc-b.yaml` files in this repo before
   merging the companion `cluster-apps` change that references them. Confirm
   Argo CD has synced the candidate templates at zero replicas on all three
   stage clusters.
2. Before the cutover, check all three live source pods against the candidate
   values. Confirm the serving slot and source deployment UUID, that the
   destination slot is free, that the destination UUID is fresh and shared
   across the three parties, and that there is capacity for both cohorts.
   Check the destination ServiceAccount and Pod Identity association for
   each party, peer DNS and TLS, and Datadog coverage for both deployments.
   Re-render the candidate if the running source has changed.
3. In the coordinated stage window, set the `iris-ampc-b` replica override to
   one for all three parties in a single `cluster-apps` change. With
   `apps-bootstrap` auto-sync on, merging this change starts the handoff.
   Watch preload, source drain, peer agreement, and `serving=true` on all
   three candidates. The anonymous statistics server and scheduled jobs
   have their own switch after the matching handoff.
4. Once all three candidates are serving, explicitly scale the source
   `ampc-hnsw-b` Deployments to zero in Git and verify that the source pods
   terminate. The Deployment controller only manages replicas of its own
   Deployment. Verify fresh and duplicate signup, reauth, and monitoring
   after the switch, and record the time to serving and source termination.

Before rolling back, check the durable handoff state on all three parties.
If the full source cohort is still serving and no party has sealed, scale
the candidates back to zero and check the handoff state again. If any party
has sealed or the state is uncertain, follow the
[CPU-cell recovery procedure](cpu-cell-ownership.md#interrupted-handoff).
