"""Hollow models (typical of TRELLIS): the surface is a thin shell with an outer and a hidden
inner wall. Motion nodes that land on the inner wall get a motion the video says nothing about, so
the inner wall drifts and pokes through (a "second tail"). ``outer_faces`` finds the faces that can
be seen from outside; the rest is then bound to the nearest visible surface."""

import dataclasses

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

TOL = 0.01  # of the half size


@torch.no_grad()
def outer_faces(vertices, faces, device, size=512, samples=6_000_000, seed=0):
    """(F,) bool: faces whose front side is seen from outside, from directions all around, and
    how often faces were seen from behind instead (0: clean winding)."""
    v = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=device)
    v = v - (v.amin(0) + v.amax(0)) / 2
    v = v / v.norm(dim=1).max()
    f = torch.as_tensor(np.asarray(faces), device=device).long()
    tri = v[f]
    cross = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = cross.norm(dim=1)
    normals = cross / area.clamp_min(1e-20)[:, None]
    centers = tri.mean(1)

    gen = torch.Generator(device=device).manual_seed(seed)
    cdf = area.double().cumsum(0)
    pick = torch.searchsorted(cdf, torch.rand(samples, generator=gen, device=device, dtype=torch.float64) * cdf[-1])
    pick = pick.clamp_max(len(f) - 1)
    r = torch.rand(samples, 2, generator=gen, device=device)
    s = r[:, :1].sqrt()
    t = tri[pick]
    points = torch.cat([(1 - s) * t[:, 0] + s * (1 - r[:, 1:]) * t[:, 1] + s * r[:, 1:] * t[:, 2], centers])
    del r, s, t

    directions = torch.as_tensor(np.array(trimesh.creation.icosphere(subdivisions=2).vertices), dtype=torch.float32, device=device)
    front, strict_front, back = (torch.zeros(len(f), dtype=torch.int32, device=device) for _ in range(3))
    for d in directions:
        up = d.new_tensor([0.0, 1, 0] if abs(d[1]) < 0.9 else [1.0, 0, 0])
        x_axis = torch.nn.functional.normalize(torch.linalg.cross(up, d), dim=0)
        y_axis = torch.linalg.cross(d, x_axis)

        def project(p):
            x = ((p @ x_axis + 1.01) / 2.02 * size).long()
            y = ((p @ y_axis + 1.01) / 2.02 * size).long()
            return y * size + x, p @ d

        pixel, depth = project(points)
        buffer = torch.full((size * size,), -9.0, device=device).scatter_reduce_(0, pixel, depth, "amax")
        pixel, depth = project(centers)
        cos = normals @ d
        gap = buffer[pixel] - depth
        front += (gap < TOL) & (cos > 0.5)
        # a hidden wall lies just behind the outer one: only count what is right at the front
        strict_front += (gap < 0.002) & (cos > 0.6)
        back += (gap < 0.002) & (cos < -0.6)
    # Models with flipped or mixed winding: both sides count.
    flipped = float((back * area).sum() / (strict_front * area).sum().clamp_min(1e-9))
    if flipped > 0.5:
        front = front + back
    return (front > 0).cpu().numpy(), flipped


def keep_outer(reference, device, min_hidden=0.1):
    """Reduce a ``MeshReference`` to its outer surface, in place. Every input vertex keeps a place
    in the skinning: hidden ones take the joints of the nearest outer vertex. Returns the hidden
    share of the area (0 when the mesh is left alone)."""
    mesh = reference.mesh
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    outer, _ = outer_faces(vertices, faces, device)
    area = mesh.area_faces
    hidden = 1 - area[outer].sum() / max(area.sum(), 1e-12)
    if hidden < min_hidden or outer.sum() < 100:
        return 0.0
    kept = np.unique(faces[outer])
    place = np.full(len(vertices), -1)
    place[kept] = np.arange(len(kept))
    rest = np.flatnonzero(place < 0)
    new_faces = place[faces[outer]]
    if len(rest):
        place[rest] = cKDTree(vertices[kept]).query(vertices[rest])[1]
    reference.mesh = trimesh.Trimesh(vertices[kept], new_faces, process=False)
    reference.points = reference.points[torch.as_tensor(kept, device=reference.points.device)]
    reference.asset_indices = reference.asset_indices[kept]
    reference.welded = dataclasses.replace(
        reference.welded, mesh=reference.mesh, vertex_map=place[reference.welded.vertex_map],
        representatives=reference.welded.representatives[kept])
    return float(hidden)
