# Iris MPC Quantum Box key provisioning

[`keys-staging.json`](../keys-staging.json) and [`keys.json`](../keys.json) serve staging and production respectively. The optional `iris.quantum_box.parties` section mirrors `iris.parties` so both legacy Curve25519 keys and Quantum Box (X-Wing) keys coexist during migration. Party slugs are `fau` (party `0`), `berkeley-university` (party `1`), and `kaist-university` (party `2`).

## Secret custody and rotation

Quantum Box keys follow the same Secrets Manager + S3 model as legacy `ecdh-private-key-*` keys:

- **Secrets Manager secret (`eu-central-1`):** `{env}/iris-mpc/quantum-box-private-key-{party_id}` stores the base64-encoded 32-byte X-Wing seed as `SecretString`. AWS Secrets Manager manages `AWSCURRENT` and `AWSPREVIOUS` version stages for rotation.
- **S3 public key object:** `quantum-box-public-key-{party_id}` in the environment's public keys bucket (served alongside `public-key-{party_id}` via the existing PKI endpoint).

Run the shared [`key-manager`](https://github.com/worldcoin/ampc-common/tree/main/key-manager) from `worldcoin/ampc-common` (`ghcr.io/worldcoin/ampc-key-manager`) in a temporary pod in the party's AMPC namespace (using the existing `ampc-hnsw` ServiceAccount / Pod Identity role). On initial setup, run `rotate` **twice** so both `AWSCURRENT` and `AWSPREVIOUS` are populated:

```sh
key-manager \
  --node-id "$party_id" \
  --env "$environment" \
  --region eu-central-1 \
  --app-name iris-mpc \
  --key-type quantum-box \
  --public-key-bucket-name "$public_key_bucket_name" \
  --public-key-bucket-region "$public_key_bucket_region" \
  rotate --dry-run false
```

Validate that the `AWSCURRENT` seed in Secrets Manager derives the published S3 public key:

```sh
key-manager \
  --node-id "$party_id" \
  --env "$environment" \
  --region eu-central-1 \
  --app-name iris-mpc \
  --key-type quantum-box \
  --public-key-bucket-name "$public_key_bucket_name" \
  --public-key-bucket-region "$public_key_bucket_region" \
  validate --version-stage AWSCURRENT
```

## Registry format

`iris.quantum_box` contains a `parties` array with the exact same entry schema as `iris.parties`:

| Field | Contract |
| --- | --- |
| `slu` | One of `fau`, `berkeley-university`, `kaist-university`, each exactly once. |
| `pub` | HTTP(S) URL or nonempty array of mirror URLs serving the exact `key_b64` text (for example `https://pki-smpcv2-stage.worldcoin.org/quantum-box-public-key-0`). |
| `key_b64` | Canonical padded standard base64 encoding of exactly 1216 raw X-Wing public-key bytes. |
| `chk` | `sha256:` (or `sha512:`) followed by the lowercase hex digest of the ASCII `key_b64` text. |

Validate the registries before merging:

```sh
python3 scripts/check-key-checksums.py keys-staging.json --repository worldcoin/iris-mpc --repo-root .
python3 scripts/check-key-checksums.py keys.json --repository worldcoin/iris-mpc --repo-root .
```

CI verifies that every `pub` URL matches `key_b64` and `chk`, every Quantum Box key decodes to 1216 bytes, and no key is duplicated across parties.
