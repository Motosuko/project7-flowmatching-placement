"""Stream Bookshelf inputs while keeping the original placement lines intact."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            fields = line.split(b"#", 1)[0].replace(b":", b" : ").split()
            if fields and fields[0] != b"UCLA":
                yield fields


@dataclass
class Bookshelf:
    files: dict[str, Path]
    names: dict[bytes, int]
    size: np.ndarray
    xy_ll: np.ndarray
    is_fixed: np.ndarray
    rows: np.ndarray
    pin_node: np.ndarray
    net_ptr: np.ndarray
    pin_offset: np.ndarray
    net_weight: np.ndarray

    @property
    def lower(self):
        return np.array([self.rows[:, 2].min(), self.rows[:, 0].min()])

    @property
    def upper(self):
        y, height, origin, width, spacing, sites = self.rows.T
        return np.array([(origin + width + spacing * (sites - 1)).max(), (y + height).max()])

    @property
    def row_height(self):
        return float(np.min(self.rows[:, 1]))


def read_bookshelf(aux: Path) -> Bookshelf:
    header, delimiter, body = aux.read_text(encoding="ascii").partition(":")
    if not delimiter or header.strip() != "RowBasedPlacement":
        raise ValueError(f"Invalid Bookshelf manifest: {aux}")
    files = {Path(name).suffix[1:]: aux.parent / name for name in body.split()}
    nodes = iter(records(files["nodes"]))
    count = int(next(nodes)[-1])
    terminal_count = int(next(nodes)[-1])
    names = {}
    size = np.empty((count, 2), dtype=np.float64)
    fixed = np.zeros(count, dtype=bool)
    for index, fields in enumerate(nodes):
        name, width, height, *kind = fields
        if index >= count or name in names:
            raise ValueError(f"Invalid node list in {files['nodes']}")
        names[name] = index
        size[index] = (float(width), float(height))
        fixed[index] = bool(kind and kind[0].lower() in {b"terminal", b"terminal_ni"})
    if len(names) != count or fixed.sum() != terminal_count:
        raise ValueError(f"Wrong node or terminal totals in {files['nodes']}")

    xy = np.full((count, 2), np.nan)
    for fields in records(files["pl"]):
        node = names[fields[0]]
        if np.isfinite(xy[node, 0]):
            raise ValueError(f"Repeated placement for {fields[0]!r}")
        xy[node] = (float(fields[1]), float(fields[2]))
        fixed[node] |= fields[-1] in {b"/FIXED", b"/FIXED_NI"}
    if not np.isfinite(xy).all():
        raise ValueError(f"Missing or invalid coordinates in {files['pl']}")

    rows = []
    values = {}
    for fields in records(files["scl"]):
        key = fields[0].lower()
        if key in {b"coordinate", b"height", b"sitewidth", b"sitespacing"}:
            values[key] = float(fields[-1])
        elif key == b"subroworigin":
            rows.append([values[b"coordinate"], values[b"height"], float(fields[2]),
                         values[b"sitewidth"], values[b"sitespacing"], float(fields[-1])])
    if not rows:
        raise ValueError(f"No placement rows in {files['scl']}")

    nets = iter(records(files["nets"]))
    net_count = int(next(nets)[-1])
    pin_count = int(next(nets)[-1])
    owners = np.empty(pin_count, dtype=np.int32)
    offset = np.zeros((pin_count, 2), dtype=np.float32)
    ptr = np.zeros(net_count + 1, dtype=np.int32)
    weights = np.ones(net_count, dtype=np.float32)
    weight_by_name = {}
    if "wts" in files:
        for fields in records(files["wts"]):
            if len(fields) == 2 and fields[0] != b"NumNets":
                weight_by_name[fields[0]] = float(fields[1])
    index = 0
    nets_read = 0
    for fields in nets:
        if fields[0] != b"NetDegree" or nets_read >= net_count:
            raise ValueError(f"Invalid net header in {files['nets']}")
        degree = int(fields[2])
        if len(fields) > 3:
            weights[nets_read] = weight_by_name.get(fields[3], 1.0)
        for _ in range(degree):
            pin = next(nets)
            owners[index] = names[pin[0]]
            if b":" in pin:
                offset[index] = (float(pin[-2]), float(pin[-1]))
            index += 1
        nets_read += 1
        ptr[nets_read] = index
    if index != pin_count or nets_read != net_count:
        raise ValueError(f"Wrong pin or net totals in {files['nets']}")
    return Bookshelf(files, names, size, xy, fixed, np.asarray(rows), owners, ptr, offset, weights)


def write_pl(design: Bookshelf, xy_ll: np.ndarray, path: Path) -> None:
    """Update movable positions, preserving names, orientations and fixed lines."""
    if xy_ll.shape != design.xy_ll.shape or not np.isfinite(xy_ll).all():
        raise ValueError("Expected one finite XY pair per Bookshelf object")
    path.parent.mkdir(parents=True, exist_ok=True)
    with design.files["pl"].open("rb") as original, path.open("wb") as output:
        for line in original:
            fields = line.split(maxsplit=1)
            index = design.names.get(fields[0]) if fields else None
            if index is None or design.is_fixed[index]:
                output.write(line)
                continue
            x, y = xy_ll[index]
            # The suffix includes orientation and the original newline.
            suffix = line.split(b":", 1)[1]
            output.write(fields[0] + f" {x:.9f} {y:.9f} :".encode("ascii") + suffix)
