"""
Triangular mesh generation demo.

Demonstrates the triangular element support in GridGenerator with
the numbering rule:
    "从左到右，从上到下，先右后上"
    (left to right, top to bottom, right triangle first, then upper)

Each quadrilateral cell is split into two triangles:
  - Triangle 1 (lower-right): (i,j) → (i+1,j) → (i+1,j+1)
  - Triangle 2 (upper-left):  (i,j) → (i+1,j+1) → (i,j+1)

Elements are ordered: iterate i (left→right), iterate j (top→bottom).
For each cell, triangle 1 comes first, then triangle 2.

Usage:
    python -m model.examples.example_triangular_mesh
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from model.grid import GridGenerator


def main():
    print("=" * 60)
    print("  Triangular Mesh Generation Demo")
    print("=" * 60)

    nx, ny = 4, 4
    grid = GridGenerator(L=1.0, nx=nx, ny=ny)
    tri_nodes, tri_elements = grid.generate_triangle_mesh()

    n_quads = (nx - 1) * (ny - 1)
    n_tris = len(tri_elements)

    print(f"\nGrid: {nx}×{ny} nodes")
    print(f"  Quad cells:  {n_quads}")
    print(f"  Tri cells:   {n_tris} (2 × {n_quads})")
    print(f"  Nodes shape: {tri_nodes.shape}")
    print(f"  Elements shape: {tri_elements.shape}")

    # Verify the numbering rule
    print("\nVerifying numbering rule ...")

    def node_idx(i, j):
        return i * ny + j

    e = 0
    for i in range(nx - 1):
        for j in range(ny - 2, -1, -1):
            v0 = node_idx(i, j)
            v1 = node_idx(i + 1, j)
            v2 = node_idx(i, j + 1)
            v3 = node_idx(i + 1, j + 1)

            tri1 = tri_elements[e]
            tri2 = tri_elements[e + 1]

            assert list(tri1) == [v0, v1, v3], \
                f"Tri {e}: expected [{v0},{v1},{v3}], got {list(tri1)}"
            assert list(tri2) == [v0, v3, v2], \
                f"Tri {e+1}: expected [{v0},{v3},{v2}], got {list(tri2)}"

            e += 2

    print("  All triangle connectivity verified OK")

    # Show node coordinates for a few cells
    print("\nSample cell (i=1, j=ny-2):")
    i_sample, j_sample = 1, ny - 2
    for name, idx in [("v0", node_idx(i_sample, j_sample)),
                       ("v1", node_idx(i_sample + 1, j_sample)),
                       ("v2", node_idx(i_sample, j_sample + 1)),
                       ("v3", node_idx(i_sample + 1, j_sample + 1))]:
        print(f"  {name}[{idx}] = ({tri_nodes[idx, 0]:.2f}, {tri_nodes[idx, 1]:.2f})")

    # Torch conversion test
    try:
        import torch
        nodes_t, elems_t = grid.to_torch_triangles()
        print(f"\nTorch tensors: nodes {nodes_t.shape}, elements {elems_t.shape}")
    except ImportError:
        print("\nPyTorch not available — skipping tensor test.")

    print("\nTriangular mesh demo complete.")


if __name__ == "__main__":
    main()
