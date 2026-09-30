import numpy as np


class Example32:
    """The unchanged manufactured problem from the supplied Python program."""
    name = "Example 3.2"
    L = 1.0
    final_time = 1.0
    permeability = 2.0 * np.eye(2)
    porosity = 1.0
    diffusion = 1.0e-5
    darcy_time_degree = 1

    @staticmethod
    def exact_velocity(x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        return np.stack((t*np.sin(np.pi*x)*np.cos(np.pi*y),
                         -t*np.cos(np.pi*x)*np.sin(np.pi*y)), axis=-1)

    @staticmethod
    def exact_pressure(x, y, t):
        return t*np.cos(np.pi*x)*np.cos(np.pi*y)

    @staticmethod
    def exact_pressure_gradient(x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        return np.stack((-np.pi*t*np.sin(np.pi*x)*np.cos(np.pi*y),
                         -np.pi*t*np.cos(np.pi*x)*np.sin(np.pi*y)), axis=-1)

    @staticmethod
    def divergence_source(x, y, t):
        return np.zeros_like(np.broadcast_arrays(x, y, t)[0], dtype=float)

    @classmethod
    def momentum_source(cls, x, y, t):
        return .5*cls.exact_velocity(x, y, t) + cls.exact_pressure_gradient(x, y, t)

    @staticmethod
    def _B(x, y):
        return np.sin(x*x) + np.cos(y*y)

    @classmethod
    def exact_concentration(cls, x, y, t):
        return np.exp(-t)*cls._B(np.asarray(x), np.asarray(y))

    @classmethod
    def exact_concentration_time_derivative(cls, x, y, t):
        return -cls.exact_concentration(x, y, t)

    @staticmethod
    def exact_concentration_gradient(x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        return np.stack((2*x*np.cos(x*x)*np.exp(-t),
                         -2*y*np.sin(y*y)*np.exp(-t)), axis=-1)

    @staticmethod
    def exact_concentration_laplacian(x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        return np.exp(-t)*(2*np.cos(x*x)-4*x*x*np.sin(x*x)
                           -2*np.sin(y*y)-4*y*y*np.cos(y*y))

    @classmethod
    def concentration_source(cls, x, y, t):
        ct = cls.exact_concentration_time_derivative(x, y, t)
        adv = np.sum(cls.exact_velocity(x, y, t)*cls.exact_concentration_gradient(x, y, t), axis=-1)
        return cls.porosity*ct + adv - cls.diffusion*cls.exact_concentration_laplacian(x, y, t)
