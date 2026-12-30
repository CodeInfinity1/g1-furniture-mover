"""Trains the value network from what happened in earlier tries.

The question it learns to answer: in this situation, how long until the object is at its goal? The
answer is a cost: waiting 5 s costs 4.4, waiting 20 s costs 12.6, never getting there costs 20.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from mover.features import FEATURES, features, mirrored
from mover.weights import save_weights

PATIENCE = 20.0  # the same as kPatience in src/value.hpp
NEVER = PATIENCE
FELL = 1.5 * PATIENCE
TOLERANCE, SLOW = 0.3, 0.1  # when an object counts as being at its goal, see Task::done


def waiting(seconds):
    return PATIENCE * (1 - np.exp(-np.asarray(seconds) / PATIENCE))


@dataclass
class Tried:
    """One try at a job, and how it ended."""

    situations: np.ndarray  # [moments, 15], every `step` seconds and at the end
    goal: tuple
    step: float
    seconds: float  # until the end
    outcome: str  # done, fell or time up
    symmetry: int = 4
    axis: float = 0.0

    def features(self, goals):
        return features(self.situations, goals, self.symmetry, self.axis)

    def times(self):
        return np.minimum(self.step * np.arange(len(self.situations)), self.seconds)


def _as_it_was(tried, network):
    """The goal it really had."""
    seen = tried.features(np.tile(tried.goal, (len(tried.situations), 1)))
    left = tried.seconds - tried.times()
    if tried.outcome == "done":
        rest = 0.0
    elif tried.outcome == "fell":
        rest = FELL
    else:
        rest = NEVER if network is None else float(network(seen[-1:])[0])
    return seen, waiting(left) + np.exp(-left / PATIENCE) * rest


def _in_hindsight(tried, count, rng):
    """Goals that the object reached without anybody having asked for it."""
    place = tried.situations[:, 9:11]
    slow = np.linalg.norm(tried.situations[:, 12:14], axis=1) < SLOW
    moved = np.linalg.norm(place - place[0], axis=1) > TOLERANCE
    ends = np.flatnonzero(slow & moved)
    if len(ends) == 0:
        return
    times = tried.times()
    for end in rng.choice(ends, count):
        goal = place[end] + rng.uniform(-TOLERANCE, TOLERANCE, 2) * 0.98
        there = slow & (np.abs(place - goal).max(axis=1) < TOLERANCE)
        # for every moment: the next one at which the object is there
        following = np.where(there, np.arange(len(place)), len(place))
        following = np.minimum.accumulate(following[::-1])[::-1]
        known = np.flatnonzero((following < len(place)) & (~there | (rng.random(len(place)) < 0.1)))
        yield (
            features(
                tried.situations[known],
                np.tile(goal, (len(known), 1)),
                tried.symmetry,
                tried.axis,
            ),
            waiting(times[following[known]] - times[known]),
        )


def examples(tries, network, hindsight, rng):
    """Situations and what they cost in the end.

    network: features -> cost, for tries that ran out of time. hindsight: goals per try.
    """
    seen, cost = [], []
    for tried in tries:
        parts = [_as_it_was(tried, network), *_in_hindsight(tried, hindsight, rng)]
        seen += [part[0] for part in parts]
        cost += [part[1] for part in parts]
    return np.concatenate(seen), np.concatenate(cost).astype(np.float32)


class ValueNetwork(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, 1),
        )
        with torch.no_grad():
            self.net[-1].bias.fill_(NEVER / 2)

    def forward(self, seen):
        return self.net(seen).squeeze(-1)

    @torch.no_grad()
    def predict(self, seen):
        return self(torch.as_tensor(seen)).numpy()

    def save(self, path, symmetry, axis):
        matrices = {name: value.detach().numpy() for name, value in self.named_parameters()}
        save_weights(path, matrices | {"symmetry": [symmetry], "axis": [axis]})


def fit(seen, cost, steps=4000, batch=2048, seed=0, optimism=0.7, network=None):
    """Trains a network on examples, each of them also seen in a mirror.

    optimism: 0.5 learns the mean outcome. Above that, the better outcomes count more: the next plan
    can copy what went well.
    """
    torch.manual_seed(seed)
    network = network or ValueNetwork()
    seen = torch.as_tensor(np.concatenate([seen, mirrored(seen)]))
    cost = torch.as_tensor(np.concatenate([cost, cost]).astype(np.float32))
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=5e-5)
    for _ in range(steps):
        pick = torch.randint(len(seen), (batch,))
        error = cost[pick] - network(seen[pick])
        weight = torch.where(error < 0, optimism, 1 - optimism)
        loss = (weight * error**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network
