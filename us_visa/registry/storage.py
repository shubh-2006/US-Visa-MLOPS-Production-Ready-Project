"""Conditional object stores for the isolated historical model registry."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

PREFIX = "model-registry/v1"
MAX_BYTES = 128 * 1024 * 1024


class RegistryConflict(RuntimeError):
    """A conditional write lost a race or attempted to replace an existing object."""


class ObjectMissing(FileNotFoundError):
    pass


def validate_key(key):
    path = PurePosixPath(key)
    if (not key.startswith(PREFIX + "/") or path.as_posix() != key
            or any(part in ("..", ".") or "\\" in part or ":" in part for part in path.parts)):
        raise ValueError("Invalid registry key.")
    return path


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_limited(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Registry file exceeds size limit.")
    return data


class LocalStore:
    """Filesystem store with atomic replacement and per-key writer locks."""

    def __init__(self, root):
        self.root = Path(root)

    def _path(self, key):
        return self.root.joinpath(*validate_key(key).parts)

    def get(self, key):
        try:
            data = read_limited(self._path(key))
        except FileNotFoundError as exc:
            raise ObjectMissing(key) from exc
        return data, hashlib.sha256(data).hexdigest()

    @contextmanager
    def _lock(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(path.name + ".lock")
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RegistryConflict("Local registry is locked by another writer.") from exc
        try:
            os.close(descriptor)
            yield
        finally:
            lock.unlink(missing_ok=True)

    def put(self, key, data, expected_etag=None):
        if len(data) > MAX_BYTES:
            raise ValueError("Registry file exceeds size limit.")
        path = self._path(key)
        with self._lock(path):
            try:
                _, current = self.get(key)
            except ObjectMissing:
                current = None
            if current != expected_etag:
                raise RegistryConflict("Registry object changed or already exists.")
            atomic_write(path, data)


class S3Store:
    """Use the normal AWS credential chain; never modify the legacy model key."""

    def __init__(self, bucket, region, client=None):
        self.bucket = bucket
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client("s3", region_name=region, config=Config(
                connect_timeout=5, read_timeout=30,
                retries={"mode": "standard", "total_max_attempts": 3},
                signature_version="s3v4",
            ))
        self.client = client

    @staticmethod
    def _error_code(error):
        return str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))

    def get(self, key):
        validate_key(key)
        try:
            result = self.client.get_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            if self._error_code(exc) in ("NoSuchKey", "404", "NotFound"):
                raise ObjectMissing(key) from exc
            raise
        body = result["Body"]
        try:
            if result.get("ContentLength", 0) > MAX_BYTES:
                raise ValueError("Registry object exceeds size limit.")
            data = body.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Registry object exceeds size limit.")
            return data, result["ETag"]
        finally:
            body.close()

    def put(self, key, data, expected_etag=None):
        validate_key(key)
        if len(data) > MAX_BYTES:
            raise ValueError("Registry object exceeds size limit.")
        condition = {"IfNoneMatch": "*"} if expected_etag is None else {"IfMatch": expected_etag}
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data,
                ContentType="application/json" if key.endswith(".json") else "application/octet-stream",
                **condition,
            )
        except Exception as exc:
            if self._error_code(exc) in ("PreconditionFailed", "ConditionalRequestConflict", "412", "409"):
                raise RegistryConflict("S3 conditional write failed; recheck registry state.") from exc
            raise
