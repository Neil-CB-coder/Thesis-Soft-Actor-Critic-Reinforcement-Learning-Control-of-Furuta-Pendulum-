import pathlib
import struct
import sys

import numpy as np


def components(path):
    raw = pathlib.Path(path).read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0]
    dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    records = np.frombuffer(raw, dtype=dtype, offset=84, count=count)
    vertices = records["vertices"]
    parent = np.arange(count)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    owners = {}
    for face_index, face in enumerate(vertices):
        for vertex in face:
            key = tuple(np.round(vertex, 4))
            previous = owners.setdefault(key, face_index)
            union(face_index, previous)

    groups = {}
    for face_index in range(count):
        groups.setdefault(find(face_index), []).append(face_index)

    result = []
    for face_indices in groups.values():
        points = vertices[face_indices].reshape(-1, 3)
        result.append((
            len(face_indices),
            points.min(axis=0),
            points.max(axis=0),
            points.mean(axis=0),
        ))
    return sorted(result, key=lambda item: item[0], reverse=True)


for filename in sys.argv[1:]:
    print("\n", filename)
    for index, (faces, low, high, mean) in enumerate(components(filename)[:40]):
        if faces < 12:
            continue
        print(
            index,
            "faces", faces,
            "min", np.round(low, 3),
            "max", np.round(high, 3),
            "center", np.round((low + high) / 2.0, 3),
            "mean", np.round(mean, 3),
        )
