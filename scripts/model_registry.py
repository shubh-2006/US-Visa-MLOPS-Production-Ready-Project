"""Register, verify and cache educational benchmark artifacts; no legacy writes."""

import argparse
import json
import os
from pathlib import Path

from us_visa.constants import MODEL_BUCKET_NAME, REGION_NAME
from us_visa.registry.model_registry import ModelRegistry, POINTER_KEY, version_key
from us_visa.registry.storage import LocalStore, S3Store, RegistryConflict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "s3"), default="local")
    parser.add_argument("--local-root", default="artifact/registry")
    parser.add_argument("--cache-dir", default="artifact/model_cache")
    parser.add_argument("--bucket", default=os.getenv("USVISA_MODEL_BUCKET", MODEL_BUCKET_NAME))
    parser.add_argument("--region", default=os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", REGION_NAME)))
    sub = parser.add_subparsers(dest="command", required=True)
    register = sub.add_parser("register")
    register.add_argument("--run", type=Path, required=True)
    register.add_argument("--confirm-upload", action="store_true",
                          help="Required when uploading to S3; writes only the versioned registry prefix.")
    for name in ("verify", "fetch", "promote"):
        command = sub.add_parser(name)
        command.add_argument("--version", required=True)
        if name == "promote":
            command.add_argument("--expect-current", required=True, help="Full version or 'none'.")
            command.add_argument("--confirm", action="store_true")
    sub.add_parser("status")
    rollback = sub.add_parser("rollback")
    rollback.add_argument("--expect-current", required=True)
    rollback.add_argument("--confirm", action="store_true")
    args = parser.parse_args()

    if args.command == "register" and args.backend == "s3" and not args.confirm_upload:
        parser.error("S3 register requires --confirm-upload.")
    if args.command in ("promote", "rollback") and not args.confirm:
        parser.error("Changing the benchmark pointer requires --confirm.")
    try:
        store = LocalStore(args.local_root) if args.backend == "local" else S3Store(args.bucket, args.region)
        registry = ModelRegistry(store, args.cache_dir)
        print("Backend:", args.backend)
        if args.backend == "s3":
            print("Bucket:", args.bucket)
        if args.command == "register":
            version = registry.register(args.run)
            print("Registered version:", version)
            print("Manifest:", version_key(version, "manifest.json"))
            print("Benchmark pointer unchanged.")
        elif args.command == "verify":
            print(json.dumps(registry.verify(args.version), indent=2))
            print("Integrity verification: PASSED")
        elif args.command == "fetch":
            path, hits = registry.fetch(args.version)
            print("Verified cache:", path)
            print(f"Cache hits: {hits}/3")
        elif args.command == "status":
            print(json.dumps(registry.status(), indent=2))
        else:
            expected = None if args.expect_current == "none" else args.expect_current
            result = registry.promote(args.version, expected) if args.command == "promote" else registry.rollback(expected)
            print(json.dumps(result, indent=2))
            print("Updated isolated benchmark pointer:", POINTER_KEY)
        print("Legacy S3 model.pkl unchanged; no deserialization performed.")
        return 0
    except (ValueError, OSError, RegistryConflict, KeyError, TypeError) as exc:
        print("Registry operation failed:", exc)
        return 1
    except Exception as exc:
        # Do not echo potentially sensitive credential/provider diagnostics.
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", type(exc).__name__)
        print("Registry operation failed:", code)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
