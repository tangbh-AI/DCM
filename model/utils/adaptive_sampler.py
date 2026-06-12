"""
Adaptive sampling utilities for DCM.

This module implements adaptive sampling strategies for improving
neural network training efficiency.
"""

import torch
import numpy as np
from typing import Tuple, Callable, Optional
import math


class AdaptiveSampler:
    """
    Adaptive sampler for neural network training in DCM.

    Implements Algorithm 2 from the literature for adaptive point selection.
    """

    def __init__(self, domain_bounds: list,
                 sigmas: Tuple[float, float, float] = (0.5, 10.0, 500.0),
                 stage_ratio: float = 0.25,
                 weight_threshold: float = 0.75):
        """
        Initialize adaptive sampler.

        Args:
            domain_bounds: List of (min, max) for each dimension
            sigmas: Three sigma parameters for different scales
            stage_ratio: Ratio of points to keep in each stage
            weight_threshold: Threshold for point selection
        """
        self.bounds = domain_bounds
        self.sigmas = sigmas
        self.stage_ratio = stage_ratio
        self.weight_threshold = weight_threshold
        self.dim = len(domain_bounds)

    def generate_points(self, Nc: int, f: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """
        Generate Nc adaptive points using Algorithm 2.

        Args:
            Nc: Number of points to generate
            f: Function that returns weight factor at each point

        Returns:
            Tensor of shape (Nc, dim) with sampled points
        """
        selected = []
        max_stage_points = int(Nc * self.stage_ratio)

        for sigma in self.sigmas:
            # Generate 10*Nc candidate points
            candidates = self._generate_candidates(10 * Nc)

            # Compute weights
            with torch.no_grad():
                weights = torch.exp(-f(candidates)**2 / (2 * sigma**2))

            # Select points above threshold
            mask = weights > self.weight_threshold
            if mask.any():
                good_pts = candidates[mask]
                # Randomly select up to max_stage_points
                n_keep = min(len(good_pts), max_stage_points)
                if n_keep > 0:
                    idx = torch.randperm(len(good_pts))[:n_keep]
                    selected.append(good_pts[idx])

        # Combine selected points
        if len(selected) == 0:
            # Fallback to uniform sampling
            return self._generate_candidates(Nc)
        else:
            combined = torch.cat(selected, dim=0)
            # If we have more points than needed, randomly select
            if len(combined) > Nc:
                idx = torch.randperm(len(combined))[:Nc]
                return combined[idx]
            else:
                # Fill remaining points with uniform sampling
                remaining = Nc - len(combined)
                if remaining > 0:
                    uniform_pts = self._generate_candidates(remaining)
                    return torch.cat([combined, uniform_pts], dim=0)
            return combined

    def _generate_candidates(self, n_points: int) -> torch.Tensor:
        """Generate candidate points uniformly in domain."""
        candidates = []
        for i, (min_val, max_val) in enumerate(self.bounds):
            coord = torch.rand(n_points, 1) * (max_val - min_val) + min_val
            candidates.append(coord)
        return torch.cat(candidates, dim=1)

    def importance_sampling(self, concentration: torch.Tensor,
                          n_samples: int,
                          device: torch.device) -> torch.Tensor:
        """
        Perform importance sampling based on concentration field.

        Args:
            concentration: Concentration field of shape (nx, ny)
            n_samples: Number of samples
            device: Target device

        Returns:
            Sampled points tensor
        """
        nx, ny = concentration.shape
        total_points = nx * ny

        # Normalize concentration for probability
        prob = torch.abs(concentration) + 1e-5
        prob = prob / torch.sum(prob)

        # Flatten for sampling
        prob_flat = prob.flatten()

        # Half uniform, half importance sampling
        n_uniform = n_samples // 2
        n_importance = n_samples - n_uniform

        # Uniform samples
        x_uniform = torch.rand(n_uniform, self.dim, device=device) * self.bounds[1][0]

        # Importance samples
        indices = torch.multinomial(prob_flat, n_importance, replacement=True)
        y_indices = torch.stack([
            indices // ny,
            indices % ny
        ], dim=1)
        x_importance = torch.stack([
            y_indices[:, 0].float() * (self.bounds[0][1] - self.bounds[0][0]) / (nx - 1),
            y_indices[:, 1].float() * (self.bounds[1][1] - self.bounds[1][0]) / (ny - 1)
        ], dim=1)

        return torch.cat([x_uniform, x_importance], dim=0)


class MultiScaleSampler:
    """
    Multi-scale adaptive sampler for handling different length scales.
    """

    def __init__(self, domain_bounds: list,
                 scales: list = [0.1, 1.0, 10.0],
                 samples_per_scale: list = [1000, 500, 100]):
        """
        Initialize multi-scale sampler.

        Args:
            domain_bounds: Domain boundaries
            scales: List of scale factors
            samples_per_scale: Number of samples per scale
        """
        self.domain_bounds = domain_bounds
        self.scales = scales
        self.samples_per_scale = samples_per_scale

    def generate_multi_scale_points(self, total_points: int,
                                  functions: list) -> torch.Tensor:
        """
        Generate points at multiple scales.

        Args:
            total_points: Total number of points
            functions: List of functions for each scale

        Returns:
            Combined points tensor
        """
        all_points = []
        remaining_points = total_points

        for i, (scale, f) in enumerate(zip(self.scales, functions)):
            if i == len(self.scales) - 1:
                # Last scale gets remaining points
                n_points = remaining_points
            else:
                # Distribute points according to scale
                n_points = min(int(total_points * self.samples_per_scale[i] / sum(self.samples_per_scale)),
                            remaining_points)

            if n_points > 0:
                # Create sampler for this scale
                sampler = AdaptiveSampler(
                    self.domain_bounds,
                    sigmas=(scale, scale * 2, scale * 5)
                )
                points = sampler.generate_points(n_points, f)
                all_points.append(points)
                remaining_points -= n_points

        return torch.cat(all_points, dim=0) if all_points else torch.empty((0, len(self.domain_bounds)))


class ErrorGuidedSampler:
    """
    Sampler that uses error information to guide adaptive sampling.
    """

    def __init__(self, domain_bounds: list,
                 error_threshold: float = 0.1,
                 refinement_factor: float = 2.0):
        """
        Initialize error-guided sampler.

        Args:
            domain_bounds: Domain boundaries
            error_threshold: Error threshold for refinement
            refinement_factor: Factor to increase sampling in high error regions
        """
        self.domain_bounds = domain_bounds
        self.error_threshold = error_threshold
        self.refinement_factor = refinement_factor

    def generate_error_guided_points(self, error_field: torch.Tensor,
                                   base_samples: int,
                                   device: torch.device) -> torch.Tensor:
        """
        Generate points based on error distribution.

        Args:
            error_field: Error field tensor
            base_samples: Base number of samples
            device: Target device

        Returns:
            Sampled points tensor
        """
        nx, ny = error_field.shape

        # Normalize error
        error_norm = error_field / (torch.max(error_field) + 1e-8)

        # Identify high error regions
        high_error_mask = error_norm > self.error_threshold

        # Base uniform samples
        n_uniform = base_samples // 2
        x_uniform = torch.rand(n_uniform, 2, device=device)
        x_uniform[:, 0] *= self.domain_bounds[0][1] - self.domain_bounds[0][0]
        x_uniform[:, 0] += self.domain_bounds[0][0]
        x_uniform[:, 1] *= self.domain_bounds[1][1] - self.domain_bounds[1][0]
        x_uniform[:, 1] += self.domain_bounds[1][0]

        # Additional samples in high error regions
        high_error_points = torch.sum(high_error_mask).item()
        n_additional = min(int(base_samples * self.refinement_factor), high_error_points * 2)

        if n_additional > 0 and high_error_points > 0:
            # Sample from high error regions
            error_prob = error_norm.flatten() / torch.sum(error_norm)
            indices = torch.multinomial(error_prob, n_additional, replacement=True)

            # Convert to coordinates
            y_indices = torch.stack([
                indices // ny,
                indices % ny
            ], dim=1).float()

            x_additional = torch.stack([
                y_indices[:, 0] * (self.domain_bounds[0][1] - self.domain_bounds[0][0]) / (nx - 1),
                y_indices[:, 1] * (self.domain_bounds[1][1] - self.domain_bounds[1][0]) / (ny - 1)
            ], dim=1)

            return torch.cat([x_uniform, x_additional], dim=0)

        return x_uniform