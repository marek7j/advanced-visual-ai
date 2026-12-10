"""SIREN network, adapted from the COMSM0160 Lab 7 implementation (Sitzmann et al., 2020)."""

import math

import torch
import torch.nn as nn


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features,
                 is_first=False, omega_0=30):
        super().__init__()

        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)

        with torch.no_grad():
            if is_first:
                bound = 1 / in_features
            else:
                bound = math.sqrt(6 / in_features) / omega_0

            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class Siren(nn.Module):
    def __init__(self, in_features=2, out_features=3,
                 hidden_features=256, hidden_layers=3,
                 first_omega_0=30, hidden_omega_0=30):
        super().__init__()

        layers = [
            SineLayer(
                in_features, hidden_features,
                is_first=True, omega_0=first_omega_0
            )
        ]

        for _ in range(hidden_layers):
            layers.append(
                SineLayer(
                    hidden_features, hidden_features,
                    omega_0=hidden_omega_0
                )
            )

        final_linear = nn.Linear(hidden_features, out_features)

        with torch.no_grad():
            bound = math.sqrt(6 / hidden_features) / hidden_omega_0
            final_linear.weight.uniform_(-bound, bound)

        layers.append(final_linear)

        self.net = nn.Sequential(*layers)

    def forward(self, coords):
        return self.net(coords)
