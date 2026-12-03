#!/usr/bin/env python3
"""Verify embedded public keys, their checksums, and every registry location."""

import argparse
import base64
import binascii
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


MAX_KEY_BYTES = 1024 * 1024
PARTY_ORDER = ("fau", "berkeley-university", "kaist-university")
PARTY_SLUGS = frozenset(PARTY_ORDER)
QUANTUM_BOX_KEY_BYTES = 1216
REGISTRY_ENVIRONMENTS = {"keys.json": "prod", "keys-staging.json": "stage"}
USER_AGENT = "Mozilla/5.0 (compatible; iris-mpc-key-check/1.0; +https://github.com/worldcoin/iris-mpc)"


def parse_registry(registry):
    if not isinstance(registry, dict) or not isinstance(registry.get("iris"), dict):
        raise ValueError("Expected an object containing iris.parties")
    parties = registry["iris"].get("parties")
    if not isinstance(parties, list):
        raise ValueError("iris.parties must be an array")
    if len(parties) != len(PARTY_SLUGS):
        raise ValueError("iris.parties must contain exactly three parties")

    locations = []
    slugs = set()
    for index, party in enumerate(parties):
        label = f"iris.parties[{index}]"
        if not isinstance(party, dict):
            raise ValueError(f"{label} must be an object")
        slug = party.get("slu")
        if not isinstance(slug, str) or slug not in PARTY_SLUGS or slug in slugs:
            raise ValueError(f"{label}.slu must be one of {', '.join(sorted(PARTY_SLUGS))}, each exactly once")
        slugs.add(slug)
        checksum = party.get("chk")
        if not isinstance(checksum, str):
            raise ValueError(f"{label}.chk must be a string")
        algorithm, separator, digest = checksum.partition(":")
        lengths = {"sha256": 64, "sha512": 128}
        if algorithm not in lengths or not separator:
            raise ValueError(f"{label}.chk must use sha256 or sha512")
        if not re.fullmatch(rf"[0-9a-fA-F]{{{lengths[algorithm]}}}", digest):
            raise ValueError(f"{label}.chk must contain a {lengths[algorithm]}-digit hex digest")
        key_b64 = party.get("key_b64")
        if not isinstance(key_b64, str):
            raise ValueError(f"{label}.key_b64 must be a string")
        try:
            key_data = key_b64.encode("ascii")
            actual = hashlib.new(algorithm, key_data).hexdigest()
            if actual != digest.lower():
                raise ValueError(f"Checksum mismatch: expected {algorithm}:{digest}, got {algorithm}:{actual}")
            validate_public_key(key_data)
        except ValueError as error:
            raise ValueError(f"{label}.key_b64: {error}") from error
        urls = party.get("pub")
        if isinstance(urls, str):
            urls = [urls]
        if not isinstance(urls, list) or not urls:
            raise ValueError(f"{label}.pub must be a URL or a nonempty URL array")
        for url in urls:
            if not isinstance(url, str):
                raise ValueError(f"{label}.pub URLs must be strings")
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError(f"{label}.pub must contain HTTP(S) URLs")
            if parsed.username is not None or parsed.password is not None:
                raise ValueError(f"{label}.pub URLs must not contain credentials")
            # Accessing port also rejects malformed or out-of-range ports.
            _ = parsed.port
            if "#" in url:
                raise ValueError(f"{label}.pub URLs must not contain fragments")
            locations.append((slug, url, algorithm, digest.lower(), key_data))
    return locations


def validate_public_key(data, expected_bytes=32):
    """Decode canonical padded standard base64 with the expected key size."""
    try:
        decoded = base64.b64decode(data, validate=True)
    except binascii.Error as error:
        raise ValueError(f"Key is not valid base64: {error}") from error
    # Python's strict decoder still accepts nonzero unused padding bits. Rust's
    # STANDARD decoder requires canonical padding and zero unused bits. Do not
    # strip whitespace: Oxide decodes the original key without normalization.
    if base64.b64encode(decoded) != data:
        raise ValueError("Key must use canonical standard base64")
    if len(decoded) != expected_bytes:
        raise ValueError(f"Key must decode to exactly {expected_bytes} bytes, got {len(decoded)}")
    return decoded


def quantum_box_public_keys(registry, environment):
    iris = registry.get("iris") if isinstance(registry, dict) else None
    if not isinstance(iris, dict):
        raise ValueError("Expected an iris registry object")
    if "quantum_box" not in iris:
        return set()
    document = iris["quantum_box"]
    if not isinstance(document, dict) or set(document) - {"version", "environment", "current", "previous"}:
        raise ValueError("iris.quantum_box must contain version, environment, current and optional previous")
    if type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("iris.quantum_box.version must be 1")
    if environment not in REGISTRY_ENVIRONMENTS.values() or document.get("environment") != environment:
        raise ValueError("iris.quantum_box.environment must match the registry source (stage or prod)")

    generations = set()
    key_ids = set()
    public_keys = set()
    for slot in ("current", "previous"):
        if slot == "previous" and slot not in document:
            continue
        label = f"iris.quantum_box.{slot}"
        key_set = document.get(slot)
        if not isinstance(key_set, dict) or set(key_set) != {"generation", "parties"}:
            raise ValueError(f"{label} must contain generation and parties")
        generation = key_set["generation"]
        if type(generation) is not int or not 1 <= generation <= 0xffffffff or generation in generations:
            raise ValueError(f"{label}.generation must be a distinct positive u32")
        generations.add(generation)
        parties = key_set["parties"]
        if not isinstance(parties, list) or len(parties) != len(PARTY_ORDER):
            raise ValueError(f"{label}.parties must contain exactly three parties")
        for party_id, (party, slug) in enumerate(zip(parties, PARTY_ORDER)):
            entry = f"{label}.parties[{party_id}]"
            if not isinstance(party, dict) or set(party) != {"slu", "key_id", "key_b64", "chk"}:
                raise ValueError(f"{entry} must contain slu, key_id, key_b64 and chk")
            if party["slu"] != slug:
                raise ValueError(f"{entry}.slu must be {slug}")
            if not isinstance(party["key_b64"], str):
                raise ValueError(f"{entry}.key_b64 must be a string")
            try:
                key_data = party["key_b64"].encode("ascii")
                key_bytes = validate_public_key(key_data, QUANTUM_BOX_KEY_BYTES)
            except ValueError as error:
                raise ValueError(f"{entry}.key_b64: {error}") from error
            if party["chk"] != f"sha256:{hashlib.sha256(key_data).hexdigest()}":
                raise ValueError(f"{entry}.chk checksum mismatch")
            if key_bytes in public_keys:
                raise ValueError(f"{entry}.key_b64 reuses a public key")
            key_id = party["key_id"]
            prefix = f"iris-mpc/quantum-box/v1/{environment}/{party_id}/{generation}\0".encode("ascii")
            if not isinstance(key_id, str) or key_id in key_ids or key_id != hashlib.sha256(prefix + key_bytes).hexdigest():
                raise ValueError(f"{entry}.key_id must be unique and match the public key and its context")
            key_ids.add(key_id)
            public_keys.add(key_bytes)
    return public_keys


def unique_fields(pairs):
    document = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"Duplicate JSON field: {key}")
        document[key] = value
    return document


def load_registry(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def checkout_path(url, repository, repo_root):
    """Map this repository's main URLs to the proposed checkout contents."""
    parsed = urlsplit(url)
    if not repository or parsed.hostname != "raw.githubusercontent.com":
        return None
    default_port = 443 if parsed.scheme == "https" else 80
    if parsed.username is not None or parsed.password is not None or parsed.port not in (None, default_port):
        raise ValueError("Raw GitHub URLs must not contain credentials or non-default ports")
    for ref in ("refs/heads/main", "main"):
        prefix = f"/{repository}/{ref}/"
        if parsed.path.startswith(prefix) and not parsed.query:
            root = Path(repo_root).resolve()
            relative = unquote(parsed.path[len(prefix):])
            relative_path = Path(relative)
            if not relative or relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError("Repository key path must stay inside the checkout")
            path = root
            for component in relative_path.parts:
                path = path / component
                if path.is_symlink():
                    raise ValueError("Repository key path must not contain symlinks")
            path = path.resolve()
            if not relative or not path.is_relative_to(root):
                raise ValueError("Repository key path must stay inside the checkout")
            return path
    return None


def verify_registry(registry, repository=None, repo_root=".", *, environment=None, other_registry=None):
    locations = parse_registry(registry)
    public_keys = quantum_box_public_keys(registry, environment)
    if other_registry is not None:
        other_environment = {"stage": "prod", "prod": "stage"}.get(environment)
        if public_keys & quantum_box_public_keys(other_registry, other_environment):
            raise ValueError("Quantum Box public keys must be distinct across stage and prod")
    failures = 0
    for slug, url, algorithm, expected, key_data in locations:
        try:
            local_path = checkout_path(url, repository, repo_root)
            source = f"checkout:{local_path}" if local_path is not None else url
            if local_path is not None:
                response = local_path.open("rb")
            else:
                request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
                response = urlopen(request, timeout=30)
            with response:
                data = response.read(MAX_KEY_BYTES + 1)
            if len(data) > MAX_KEY_BYTES:
                raise ValueError("Key exceeds the 1 MiB download limit")
            actual = hashlib.new(algorithm, data).hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch: expected {algorithm}:{expected}, got {algorithm}:{actual}")
            if data != key_data:
                raise ValueError("Key differs from key_b64")
            print(f"OK: {slug} {url} (source: {source})")
        except (OSError, ValueError) as error:
            failures += 1
            print(f"FAIL: {slug} {url}: {error}", file=sys.stderr)
    print(f"Checked {len(locations)} key locations; {failures} failed.")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", nargs="?", type=Path, default=Path("keys.json"))
    parser.add_argument("--repository", help="owner/repo whose main raw URLs should use local files")
    parser.add_argument("--repo-root", type=Path, help="Checkout root (defaults to the registry directory)")
    parser.add_argument("--environment", choices=("stage", "prod"), help="Expected environment for a registry snapshot")
    parser.add_argument("--other-registry", type=Path, help="Registry for the other environment, to check for reused Quantum Box keys")
    args = parser.parse_args()
    path = args.registry
    try:
        return verify_registry(
            load_registry(path),
            args.repository,
            args.repo_root if args.repo_root is not None else path.resolve().parent,
            environment=args.environment or REGISTRY_ENVIRONMENTS.get(path.name),
            other_registry=load_registry(args.other_registry) if args.other_registry else None,
        )
    except (OSError, ValueError) as error:
        print(f"Invalid key registry: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
