import numpy as np
from vem_t import make_mesh, solve, Config


def test_mesh_counts_and_domain_area():
    q=make_mesh('quadrilateral',4); t=make_mesh('triangle',4); p=make_mesh('pentagon',4)
    assert q.num_cells==16 and t.num_cells==32 and p.num_cells==16
    for m in (q,t,p): assert np.isclose(np.sum(m.areas),1.0,atol=1e-10)


def test_quadrilateral_reference_errors():
    r=solve('quadrilateral',4,time_steps=32,config=Config(characteristic_reconstruction='projected'))
    assert np.isclose(r['darcy_errors']['velocity_l2'],5.65036e-2,rtol=2e-5)
    assert np.isclose(r['darcy_errors']['pressure_l2'],1.56672e-1,rtol=2e-5)
    assert np.isclose(r['errors']['concentration_l2'],1.71631e-2,rtol=3e-3)


def test_mass_residual():
    for kind in ('quadrilateral','triangle'):
        r=solve(kind,3,time_steps=3)
        assert r['darcy_solution']['mass_residual_l2'] < 1e-9
    r=solve('pentagon',4,time_steps=3)
    assert r['darcy_solution']['mass_residual_l2'] < 1e-9


def test_every_pentagonal_cell_has_five_edges():
    for n in (4,8,12):
        assert set(map(len,make_mesh('pentagon',n).cells)) == {5}
