"""Loose pieces of a mesh (eyes, buttons, trim: common in TRELLIS output).

ActionMeshV2 spreads 128 motion nodes over the surface and moves every vertex along mesh edges
from them. A disconnected piece that holds no node (or too few to fix its rotation) is left
behind, or spins, while the body moves. ``bridge_edges`` links such pieces to the nearest
surface that is well covered, so that they ride along with it."""

import numpy as np
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MIN_NODES = 8  # a piece with at least this many nodes moves on its own
MAX_LINKS = 64  # per piece


def bridge_edges(vertices, edges, node_indices):
    count = len(vertices)
    _, labels = connected_components(trimesh.graph.edges_to_coo(edges, count=count), directed=False)
    nodes = np.bincount(labels[node_indices], minlength=labels.max() + 1)
    solid = nodes >= MIN_NODES
    if not solid.any():
        solid[nodes.argmax()] = True
    used = np.zeros(count, dtype=bool)
    used[np.unique(edges)] = True
    anchors = np.flatnonzero(solid[labels] & used)
    loose = np.flatnonzero(~solid[labels])
    if len(loose) == 0 or len(anchors) == 0:
        return edges, 0
    _, nearest = cKDTree(vertices[anchors]).query(vertices[loose])
    order = np.argsort(labels[loose], kind="stable")
    loose, nearest = loose[order], nearest[order]
    starts = np.flatnonzero(np.r_[True, np.diff(labels[loose]) != 0])
    links = []
    for a, b in zip(starts, np.r_[starts[1:], len(loose)]):
        pick = np.unique(np.linspace(a, b - 1, min(b - a, MAX_LINKS)).astype(int))
        links.append(np.stack([loose[pick], anchors[nearest[pick]]], 1))
    return np.concatenate([edges, *links]).astype(edges.dtype), len(starts)
