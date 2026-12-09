"""Where raw encounter data comes from: the public UCI archive, a local file, or S3.

S3 paths are read through pandas/fsspec (`pip install s3fs`), which is how the same code runs
inside a SageMaker Processing or Training job against `s3://` inputs.
"""

from __future__ import annotations

import hashlib
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from synthbench.exceptions import ConfigError

logger = logging.getLogger(__name__)

UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
UCI_FILENAME = "diabetic_data.csv"
DOWNLOAD_TIMEOUT_S = 120


def read_raw(source: str, cache_dir: Path) -> pd.DataFrame:
    """Load raw encounters. `source` is "uci", a local CSV path, or an s3:// URI."""
    if source == "uci":
        path = _download_uci(cache_dir)
    elif source.startswith("s3://"):
        return pd.read_csv(source, keep_default_na=False)
    else:
        path = Path(source)
        if not path.exists():
            raise ConfigError(f"data source not found: {path}")
    return pd.read_csv(path, keep_default_na=False)


def fingerprint(frame: pd.DataFrame) -> str:
    """Stable content hash of a table, recorded in run manifests for data lineage."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _download_uci(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / UCI_FILENAME
    if csv_path.exists():
        return csv_path
    logger.info("downloading UCI dataset", extra={"url": UCI_URL})
    with urllib.request.urlopen(UCI_URL, timeout=DOWNLOAD_TIMEOUT_S) as resp:
        payload = resp.read()
    data = _extract(payload, UCI_FILENAME)
    tmp = csv_path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(csv_path)  # atomic: a crashed download never leaves a half-written cache file
    return csv_path


def _extract(payload: bytes, filename: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        member = next((n for n in names if n.endswith(filename)), None)
        if member is not None:
            return archive.read(member)
        nested = next((n for n in names if n.endswith(".zip")), None)
        if nested is None:
            raise ConfigError(f"{filename} not found in archive: {names}")
        return _extract(archive.read(nested), filename)
