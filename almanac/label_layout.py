"""Portable display-only label positions, bound to a verified dataset."""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


def dataset_identity(dataset):
    """Return a fingerprint of the dataset's inputs and file records, without I/O."""
    fields = ("run_id", "topo", "stars", "algorithm", "files")
    record = {key: dataset.manifest[key] for key in fields}
    encoded = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {"run_id": record["run_id"], "sha256": hashlib.sha256(encoded).hexdigest()}


def validate_positions(positions, specifications=None):
    """Validate canonical segment arc fractions in [0,1]; raise ValueError.

    Keys identify event, body, contiguous visible segment and repeat slot.
    If label specifications are supplied, unknown segments are also rejected.
    """
    if not isinstance(positions, dict):
        raise ValueError("标签位置必须为对象")
    known = None if specifications is None else {s.label_id for s in specifications}
    pattern = r"(rise|set|transit):(Mercury|Venus|Mars|Jupiter|Saturn|Star[1-8]):\d+:[0-3]"
    for key, value in positions.items():
        if not isinstance(key, str) or re.fullmatch(pattern, key) is None:
            raise ValueError(f"标签编号无效：{key}")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"标签位置必须为 0 到 1 的有限数值：{key}")
        if known is not None and key.rsplit(":", 1)[0] not in known:
            raise ValueError(f"当前图中不存在该标签曲线：{key}")


def save_layout(path, dataset, positions):
    """Atomically save a complete visible-label snapshot as UTF-8 JSON.

    Positions use canonical arc fractions, independent of export DPI. Existing
    files are replaced; the caller handles interactive overwrite confirmation.
    OSError/ValueError propagate; dataset files are never modified.
    """
    validate_positions(positions)
    path = Path(path)
    record = {"schema_version": 1, "dataset": dataset_identity(dataset),
              "positions": positions}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_layout(path, dataset):
    """Read positions for this exact dataset; reject malformed/mismatched JSON."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("排版文件不是有效的 UTF-8 JSON") from exc
    if (not isinstance(record, dict) or set(record) != {"schema_version", "dataset", "positions"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1):
        raise ValueError("不支持的排版文件格式")
    if record["dataset"] != dataset_identity(dataset):
        raise ValueError("排版文件属于其他数据集，请打开对应数据目录")
    validate_positions(record["positions"])
    return record["positions"]


def project_fraction(points, position):
    """Project a display-pixel point onto one polyline; return its arc fraction.

    points is an N×2 finite array in canonical order; position is a pixel pair.
    Zero-length edges are ignored. Invalid or degenerate inputs raise ValueError.
    No data coordinates or astronomical samples are altered.
    """
    points = np.asarray(points, dtype=float)
    position = np.asarray(position, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or position.shape != (2,) or not np.isfinite(points).all()
            or not np.isfinite(position).all()):
        raise ValueError("曲线或鼠标坐标无效")
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if not np.any(lengths > 0):
        raise ValueError("曲线长度为零")
    fraction = np.clip(np.divide(np.sum((position - points[:-1]) * edges, axis=1),
                                 lengths ** 2, out=np.zeros_like(lengths),
                                 where=lengths > 0), 0, 1)
    projected = points[:-1] + edges * fraction[:, None]
    index = np.argmin(np.sum((projected - position) ** 2, axis=1))
    distance = np.r_[0, np.cumsum(lengths)]
    return float((distance[index] + fraction[index] * lengths[index]) / distance[-1])
