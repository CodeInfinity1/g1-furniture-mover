"""Trains the value network from games, in which robots only play around with the object.

It learns to answer: in this situation, how long until the object is at its goal? The answer is a
cost: waiting 5 s costs 4.4, waiting 20 s costs 12.6, never getting there costs 20.

Nobody in the games tries to bring the object anywhere. Two ideas make them useful all the same:

- Hindsight: wherever the object ended up, somebody could have wanted it there.
- The best of eight: from every moment, eight robots tried something else for 1.5 s. Waiting for the
  best of them is all it costs: either the object is at the goal by then, or the network says what
  the rest will cost from there. So good moves of different robots get joined to a long way.
"""

import copy

import numpy as np
import torch
from torch import nn

from mover.features import FEATURES, features, mirrored
from mover.weights import save_weights

PATIENCE = 20.0  # the same as kPatience in src/value.hpp
NEVER = PATIENCE
FELL = 1.5 * PATIENCE
FALL_HEIGHT = 0.6
TOLERANCE, SLOW = 0.3, 0.1  # when an object counts as being at its goal, see Task::done
STEP = 0.1  # seconds between two moments


def waiting(seconds):
    return PATIENCE * (1 - torch.exp(-seconds / PATIENCE))


def at_goal(situations, goals):
    away = (situations[..., 9:11] - goals).abs().amax(dim=-1)
    return (away < TOLERANCE) & (situations[..., 12:14].norm(dim=-1) < SLOW)


class Memory:
    """All rounds of all games: the first ones, and those that were added later, after practice."""

    def __init__(self, symmetry, axis):
        self.symmetry, self.axis = symmetry, axis
        self.futures = torch.empty(0)  # [round, robot, moment, number]
        self.last = torch.empty(0, dtype=torch.long)  # the last round of the same game
        self.goals = torch.empty(0, 2)  # of the job that a game is about, if there is one, or nan
        self.parts = [0]  # where the rounds begin that were added together

    def __len__(self):
        return len(self.last)

    def add(self, games, goals=None):
        """games: [game, round, robot, moment, number], from mover.play"""
        games = torch.as_tensor(games, dtype=torch.float32)
        count, rounds = games.shape[:2]
        ends = len(self) + rounds * torch.arange(1, count + 1) - 1
        self.last = torch.cat([self.last, ends.repeat_interleave(rounds)])
        goals = torch.full((count, 2), np.nan) if goals is None else torch.tensor(goals).float()
        self.goals = torch.cat([self.goals, goals.repeat_interleave(rounds, dim=0)])
        new = games.flatten(0, 1)
        self.futures = torch.cat([self.futures, new]) if len(self.futures) else new
        self.parts.append(len(self))

    def pick(self, count):
        """Random rounds. Half of them are from the first games, the others from later ones."""
        parts = torch.tensor(self.parts)
        begin, size = parts[:-1], parts.diff()
        which = torch.zeros(count, dtype=torch.long)
        if len(size) > 1:
            later = torch.randint(1, len(size), (count,))
            which = torch.where(torch.rand(count) < 0.5, which, later)
        return begin[which] + (torch.rand(count) * size[which]).long()

    def places_it_got_to(self, now):
        """Where the object was at some later time, or very close to that."""
        count, (_, robots, moments, _) = len(now), self.futures.shape
        later = now + (torch.rand(count) * (self.last[now] - now + 1)).long()
        who, when = torch.randint(robots, (count,)), torch.randint(1, moments, (count,))
        close = 1.96 * TOLERANCE * (torch.rand(count, 2) - 0.5)
        return self.futures[later, who, when, 9:11] + close

    def other_goals(self, now):
        """Any place around the object. If the game is about a job, half of them are its goal."""
        way, distance = 2 * np.pi * torch.rand(len(now), 1), 2.6 * torch.rand(len(now), 1)
        around = self.futures[now, 0, 0, 9:11] + distance * torch.cat([way.cos(), way.sin()], dim=1)
        job = self.goals[now]
        return torch.where(job.isnan() | (torch.rand(len(now), 1) < 0.5), around, job)

    def lessons(self, count, network):
        """Features of random moments with random goals, and what they cost.

        Moments at the goal are left out. The planner notices those by itself, and the network would
        have a hard time with the jump: right next to the goal it can still take very long.
        """
        now = self.pick(count)
        half = count // 2
        goals = torch.cat([self.places_it_got_to(now[:half]), self.other_goals(now[half:])])
        futures = self.futures[now]
        _, robots, moments, _ = futures.shape

        there = at_goal(futures, goals[:, None, None])
        arrived, when = there.any(dim=2), there.float().argmax(dim=2)
        end = futures[:, :, -1]
        with torch.no_grad():
            seen = self.see(end.flatten(0, 1), goals.repeat_interleave(robots, dim=0))
            rest = network(seen).view(count, robots).clamp(0, NEVER)  # a wild guess stays harmless
        rest[end[..., 3] < FALL_HEIGHT] = FELL
        gone = torch.tensor((moments - 1) * STEP)
        cost = waiting(gone) + torch.exp(-gone / PATIENCE) * rest
        cost = torch.where(arrived, waiting(when * STEP), cost).amin(dim=1)
        begin = futures[:, 0, 0]
        not_yet = ~at_goal(begin, goals)
        return self.see(begin[not_yet], goals[not_yet]), cost[not_yet]

    def see(self, situations, goals):
        return features(situations, goals, self.symmetry, self.axis)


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
        with torch.no_grad():  # nothing works until somebody shows that it does
            self.net[-1].bias.fill_(NEVER)

    def forward(self, seen):
        return self.net(seen).squeeze(-1)

    @torch.no_grad()
    def predict(self, seen):
        return self(torch.as_tensor(seen)).numpy()

    def save(self, path, symmetry, axis):
        matrices = {name: value.detach().numpy() for name, value in self.named_parameters()}
        save_weights(path, matrices | {"symmetry": [symmetry], "axis": [axis]})


def fit(memory, steps, batch=1024, seed=0, network=None, rate=1e-3):
    """Trains a network, or goes on training one."""
    torch.manual_seed(seed)
    network = ValueNetwork() if network is None else copy.deepcopy(network)
    steady = copy.deepcopy(network)  # says what the rest will cost. It follows slowly
    optimizer = torch.optim.Adam(network.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=rate / 20)
    for _ in range(steps):
        seen, cost = memory.lessons(batch, steady)
        if torch.rand(()) < 0.5:
            seen = mirrored(seen)
        loss = nn.functional.mse_loss(network(seen), cost)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for slow, fast in zip(steady.parameters(), network.parameters(), strict=True):
                slow.lerp_(fast, 0.01)
    return network
