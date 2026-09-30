"""Checks specific to the pictured T^4 mesh and its mixed VEM projector."""
import numpy as np
from vem_t import make_mesh, Config, Example32
from vem_t.solver import MixedDarcyVEM, polygon_quadrature


def test_reference_pattern_conformity_and_shape_regularity():
    for n in (2, 4, 8, 16):
        mesh = make_mesh('nonconvex', n)
        assert mesh.num_cells == n*n
        assert len(mesh.vertices) == 3*n*n + 1
        assert len(mesh.edges) == 4*n*n
        assert len(mesh.boundary_edges) == 4*n
        assert len(mesh.vertices) - len(mesh.edges) + mesh.num_cells == 1
        assert np.isclose(mesh.h_max, np.sqrt(34)/(4*n), atol=1e-13)
        concave = 0
        for k, ids in enumerate(mesh.cells):
            i, j = divmod(k, n)
            v = mesh.vertices[ids]
            edge = np.roll(v, -1, axis=0) - v
            following = np.roll(edge, -1, axis=0)
            turn = edge[:, 0]*following[:, 1] - edge[:, 1]*following[:, 0]
            reflex = np.count_nonzero(turn < -1e-12/n**2)
            concave += reflex > 0
            if 0 < i < n-1 and 0 < j < n-1:
                # Unit-scale interior cell, CCW.  The (1,1) junction is
                # collinear and belongs to several cells: do not remove it.
                expected = np.array([[0,0],[.75,.25],[1,0],[1.25,.75],
                                     [1,1],[.75,1.25],[0,1],[.25,.75]])
                assert np.allclose(n*v - [i,j], expected, atol=1e-11)
                assert reflex == 2
            delta = mesh.centers[k] - v
            radius = np.min((edge[:,0]*delta[:,1]-edge[:,1]*delta[:,0])
                            / np.linalg.norm(edge, axis=1))
            # A positive uniformly scaled ball about the centroid lies in
            # every edge half-plane, so the fan is a valid integration mesh.
            assert radius / mesh.diameters[k] >= 1/18 - 1e-10
        assert concave == n*n - 1
        boundary = mesh.vertices[mesh.edges[mesh.boundary_edges]]
        on_side = (np.all(np.isclose(boundary[:,:,0], 0), axis=1)
                   | np.all(np.isclose(boundary[:,:,0], 1), axis=1)
                   | np.all(np.isclose(boundary[:,:,1], 0), axis=1)
                   | np.all(np.isclose(boundary[:,:,1], 1), axis=1))
        assert np.all(on_side)


def test_mixed_vem_linear_reproduction_on_concave_cells():
    mesh = make_mesh('nonconvex', 4)
    darcy = MixedDarcyVEM(Example32(), mesh, Config())
    # Integrate the DOFs independently, using physical Cartesian affine
    # vector fields rather than the implementation's scaled basis formulas.
    z, w = np.polynomial.legendre.leggauss(4)
    def affine_basis(points):
        x, y = points[:,0], points[:,1]
        b = np.zeros((len(points), 2, 6))
        b[:,0,0] = 1; b[:,1,1] = 1
        b[:,0,2] = x; b[:,0,3] = y
        b[:,1,4] = x; b[:,1,5] = y
        return b
    for k, local in enumerate(darcy.locals):
        v = mesh.vertices[mesh.cells[k]]; nv = len(v)
        dofs = np.zeros((2*nv+1, 6))
        for e, (a,b) in enumerate(zip(v, np.roll(v,-1,axis=0))):
            points = .5*((1-z[:,None])*a + (1+z[:,None])*b)
            normal_ds = np.array([b[1]-a[1], a[0]-b[0]])
            normal_values = np.einsum('qij,i->qj', affine_basis(points), normal_ds)
            dofs[e] = .5*w@normal_values
            dofs[nv+e] = .25*(w*z)@normal_values
        points, weights = polygon_quadrature(v, mesh.centers[k], 6)
        delta = points-mesh.centers[k]; h = mesh.diameters[k]
        rotated = np.column_stack((delta[:,1], -delta[:,0]))/h
        dofs[-1] = np.einsum('q,qij,qi->j', weights/h,
                             affine_basis(points), rotated)
        coefficients = local['P']@dofs
        projected = np.stack([darcy.basis(p,k)@coefficients for p in points])
        assert np.allclose(projected, affine_basis(points), atol=2e-11)
        assert np.linalg.eigvalsh(local['A']).min() > 0
        # Polynomial energy must equal the exact K^{-1}-weighted integral.
        values = affine_basis(points)
        exact = np.einsum('q,qia,ij,qjb->ab', weights, values, darcy.Ki, values)
        assert np.allclose(dofs.T@local['A']@dofs, exact, atol=1e-11)
