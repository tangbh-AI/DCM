from dataclasses import dataclass, asdict
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RectBivariateSpline
from ..core.locator import PointLocator
from ..core.sampling import Sampling
from ..physics.darcy import DarcyModel
from ..physics.transport import TransportModel
from ..physics.miscible import MiscibleModel
from ..transport.tracer import NoFlowBoundary


@dataclass
class WellConfig:
    strength: float = .1
    sigma: float = .05
    injector: tuple = (.25,.25)
    producer: tuple = (.75,.75)
    mu_resident: float = .9
    mu_injected: float = 1.3
    diffusion: float = 1e-3
    porosity: float = 1.
    concentration_strength: float = 1.
    seed: int = 42
    auxiliary_n: int = 150
    octaves: int = 60
    base_smoothing: float = 50.


def make_wells(mesh,kind="double_well",config=None):
    cfg=config or (WellConfig() if kind=="double_well" else
        WellConfig(strength=.05,injector=(0,.5),producer=(1,.5),mu_resident=.6,mu_injected=1.2))
    sampling=Sampling.from_mesh(mesh); locator=PointLocator(mesh)
    meta={"benchmark":kind,"parameters":asdict(cfg),"box":mesh.metadata.get("box"),
          "recommended_bounds":[0.,1.],"darcy_update_interval":1 if kind=="double_well" else (10 if kind=="random_channel" else 5)}
    def gaussian(x,center): return np.exp(-np.sum((x-center)**2,axis=1)/(2*cfg.sigma**2))
    if kind=="double_well":
        zi=sampling.weights@gaussian(sampling.points,cfg.injector)
        zp=sampling.weights@gaussian(sampling.points,cfg.producer)
        qi=lambda x:cfg.strength*gaussian(x,cfg.injector)/zi
        qp=lambda x:cfg.strength*gaussian(x,cfg.producer)/zp
        injection=qi
        absolute=lambda x:np.ones(len(x))
        meta["well_normalization"]="same polygon quadrature as Darcy/source assembly"
    else:
        cells=locator.locate(np.array([cfg.injector,cfg.producer])).cell_ids
        if np.any(cells<0) or cells[0]==cells[1]: raise ValueError("Distinct injector and producer cells required")
        def indicator(x,k): return (locator.locate(x).cell_ids==k)/mesh.areas[k]
        qi=lambda x:cfg.strength*indicator(x,cells[0])
        qp=lambda x:cfg.strength*indicator(x,cells[1])
        injection=lambda x:cfg.concentration_strength*indicator(x,cells[0])
        def channel(x): return np.maximum(np.exp(-((x[:,1]-(.5+.1*np.sin(10*x[:,0])))/.1)**2),1e-2)
        absolute=channel
        meta["well_cells"]=cells.tolist()
        if kind=="random_channel":
            field=np.zeros((cfg.auxiliary_n,cfg.auxiliary_n))
            for j in range(cfg.octaves):
                rng=np.random.RandomState(cfg.seed+997*j+31*j*j)
                noise=gaussian_filter(rng.uniform(0.,1.,field.shape),max(.6,cfg.auxiliary_n/(cfg.base_smoothing*2**j)),mode="wrap")
                span=noise.max()-noise.min()
                if span>1e-14: noise=(noise-noise.min())/span
                field+=2.**(-j)*noise
            field=1+999*(field-field.min())/(field.max()-field.min())
            grid=np.linspace(0,1,cfg.auxiliary_n); spline=RectBivariateSpline(grid,grid,field.T)
            # Clipping the coefficient (not trajectories) enforces declared random-field bounds.
            absolute=lambda x:np.clip(spline.ev(x[:,0],x[:,1]),1,1000)*channel(x)+.01
            meta["random_auxiliary_array"]=field
            meta["random_generator"]="legacy RandomState/uniform; wrap Gaussian; per-octave minmax; spline(field.T)"
            meta["paper_conflict"]="Test5 table:5; text:10. Executed default=10. Override saved in config."
    def permeability(x,t,c):
        viscosity=((1-c)*cfg.mu_resident**(-.25)+c*cfg.mu_injected**(-.25))**(-4)
        return absolute(x)/viscosity
    darcy=DarcyModel(permeability=permeability,divergence_source=lambda x,t,c:qi(x)-qp(x))
    transport=TransportModel(cfg.porosity,lambda x,t,u,c:cfg.diffusion,lambda x,t,c:injection(x)*(1-c))
    meta["permeability_cell_array"]=absolute(mesh.kernel_points)
    return MiscibleModel(darcy,transport,lambda x:np.zeros(len(x)),metadata=meta,boundary=NoFlowBoundary())
