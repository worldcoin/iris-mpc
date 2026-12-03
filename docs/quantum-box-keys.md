# Iris MPC Quantum Box key provisioning

[`keys-staging.json`](../keys-staging.json) and [`keys.json`](../keys.json) serve staging and production respectively. The optional `iris.quantum_box` section carries inline X-Wing public keys alongside the existing `iris.parties` and PKI URLs. A source must serve the complete registry for its environment. Party positions are `0 = fau`, `1 = berkeley-university`, and `2 = kaist-university`.

## Party custody

Each party operator and Infrastructure agree on the Secrets Manager region, account, KMS key, and identities for their environment. Use the existing party deployment boundary. Staging uses `eu-central-1`; confirm the Frankfurt secret and IAM/KMS access with [POP-4581](https://linear.app/worldcoin/issue/POP-4581) and [INFRA-8007](https://linear.app/worldcoin/issue/INFRA-8007) before provisioning. Each party's runtime role needs read access to its own retained generations. Keep provisioning write access with the party operator role. The registry publisher needs only public entries.

For each new positive integer generation, pre-create an empty, KMS-encrypted secret named `{stage|prod}/iris-mpc/quantum-box-share-encryption-seed-{party-id}-{generation}` in the party's account. Use a generation number agreed by all three operators and allocate a fresh number for each rotation. The secret's `SecretBinary` is a 32-byte seed. Its immutable `VersionId` is `ampc-quantum-box-seed-v1-00000000` for every generation secret. Read by exact ARN and version ID. Preserve both across deployments. Leave automatic rotation disabled on these generation secrets.

Use a released `ghcr.io/worldcoin/ampc-key-manager` image that includes Quantum Box provisioning. Run from the party's authorized environment with the ARN Infrastructure provided. Confirm staging ARNs specify `eu-central-1`. Here `party_entry` names the public JSON file to hand off.

```sh
key-manager --env "$environment" --app-name iris-mpc --node-id "$party_id" quantum-box \
  --generation "$generation" --secret-arn "$secret_arn" provision > "$party_entry"
```

Provisioning draws fresh seed bytes from the OS for an empty generation. It emits the public key, checksum and key ID derived from the stored version. The registry publisher adds the Iris party slug during assembly. A retry of the same generation reads that version. If a concurrent write wins or a request times out, rerun with the same ARN and generation. Check the command's exit status before handing off the file. Keep seed values inside the party boundary and exchange only the JSON entry.

From the party boundary, compare the stored seed's derived key ID with the candidate registry's entry before sign-off. Copy the expected key ID from the candidate under review.

```sh
key-manager --env "$environment" --app-name iris-mpc --node-id "$party_id" quantum-box \
  --generation "$generation" --secret-arn "$secret_arn" verify --key-id "$key_id"
```

## Registry v1

`iris.quantum_box` contains `version: 1`, `environment: "stage"` or `"prod"`, a complete `current` set, and an optional complete `previous` set. Each set contains a positive `generation` (u32) and `parties` in party ID order. Each party has four fields.

| Field | Contract |
| --- | --- |
| `slu` | The party slug for the array position. |
| `key_b64` | Canonical padded standard base64 encoding of exactly 1216 raw X-Wing public-key bytes. |
| `chk` | `sha256:` followed by the lowercase SHA-256 digest of the ASCII `key_b64` text, including padding. |
| `key_id` | Lowercase hex SHA-256 of `iris-mpc/quantum-box/v1/{environment}/{party-id}/{generation}`, one NUL byte, then the raw key bytes. Integers use decimal ASCII. |

Use the trusted registry sources under the existing GitHub review and checksum policy. Committee signing is tracked in [POP-4360](https://linear.app/worldcoin/issue/POP-4360). CI checks encoding, length, checksums, context-bound IDs, party order, complete generations, and reuse among the published keys. Party operators verify derivation inside their own boundary.

## Publish and rotate

1. Confirm the current replay deadline with all operators. For rotation, schedule promotion so that each party can keep the outgoing generation available for every request that may still use it. If the previous generation is still needed and readers support only two generations, defer rotation until its replay window closes.
2. Collect one verified JSON entry per party for the same environment and generation. In a single candidate registry revision, add the complete generation as `current` and move the former `current` to `previous`, if present. Preserve the legacy entries. Run the existing validator on the candidate. A candidate filename requires `--environment stage` or `--environment prod`. Pass `--other-registry` with the other environment's registry to check for public key reuse.
3. Keep the candidate off live registry sources. Deploy and verify dual readers ([POP-4635](https://linear.app/worldcoin/issue/POP-4635)) in each party's authorized environment. Configure each reader's key-ID lookup for its party's incoming and outgoing keys using the exact generation ARN and fixed version ID. Before promotion, record the loaded key IDs and demonstrate synthetic encryption and decryption for each party, including the outgoing generation. Wait for sign-off from all three operators before making the candidate selectable by any client. Keep the writer rollout control disabled until the separate client rollout is cleared.
4. Merge the publication as a single registry change, then verify the exact generation, all three key IDs, and legacy checksum entries from each configured stage or production source. Verify the raw GitHub ref and any configured mirrors, including a refresh after their cache TTL. During staging rehearsal, test the current and previous generations with warm and cold client caches, source fallback and a one-party deployment lag. Sources must provide complete snapshots. A stale snapshot can still select the old key during the overlap. Scope sources and cache entries to the environment and contract in [POP-4636](https://linear.app/worldcoin/issue/POP-4636).
5. Keep old seeds and reader configuration until the agreed cache and replay windows have elapsed, including retry queues, dead-letter queues and retained share objects. Record expiry and retirement with all operators.

To assemble the candidate in step 2, put the public entries from the three parties in `party-0.json`, `party-1.json`, and `party-2.json`. Set `registry` to the environment's registry and `other_registry` to the other environment's registry.

```sh
jq --arg environment "$environment" --argjson generation "$generation" \
  --slurpfile party0 party-0.json --slurpfile party1 party-1.json --slurpfile party2 party-2.json '
  .iris.quantum_box.current as $outgoing
  | .iris.quantum_box = ({
      version: 1,
      environment: $environment,
      current: {generation: $generation, parties: [
        ($party0[0] + {slu: "fau"}),
        ($party1[0] + {slu: "berkeley-university"}),
        ($party2[0] + {slu: "kaist-university"})
      ]}
    } + (if $outgoing then {previous: $outgoing} else {} end))
' "$registry" > candidate.json
python3 scripts/check-key-checksums.py candidate.json --environment "$environment" \
  --other-registry "$other_registry" --repository worldcoin/iris-mpc --repo-root .
```

If a party cannot supply or load its key, keep the current registry revision live. Retry the missing party with its original ARN and generation, reassemble the full set and repeat verification. If sources diverge during publication, pause new Quantum Box writes, restore a consistent complete registry snapshot and verify each configured source after cache expiry. For a post-promotion rollback, disable new Quantum Box writes or restore the previously verified `current` set and keep the rolled-back generation readable by key ID. The registry may swap `current` and `previous` atomically. Preserve both generations while clients with stale caches or queued ciphertext can still need them. Rehearse this sequence in [POP-4638](https://linear.app/worldcoin/issue/POP-4638) before production promotion.
