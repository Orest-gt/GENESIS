"""Genome Blocks & metabolic evolution (Phase 2, H4/H8 — Spec Part 3.5).

STRICT IMPORT BOUNDARY: Does not import ``homeo.drive``.

Implements:
- Typed directed graph of Genome Blocks: Sense, Memory/Core, Act, Value, Comm, Plasticity
- Cycle validator rejecting any directed cycle that does NOT pass through a Memory/Core block
- Structural & parametric mutations (add, remove, rewire, swap impl, perturb widths/rates)
- MAP-Elites quality-diversity archive (feature descriptor grid)
- Metabolic selection: no explicit fitness function; reproduction happens when an
  organism stays balanced and holds surplus stock to pay the offspring cost.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Literal, Tuple

import numpy as np

BlockType = Literal["Sense", "Memory/Core", "Act", "Value", "Comm", "Plasticity"]
CORE_IMPLS = ("cfc", "gru", "diag_ssm")


@dataclass(frozen=True)
class BlockNode:
    node_id: int
    block_type: BlockType
    impl: str
    width: int
    time_constant: float
    lr: float
    plasticity_coef: float


@dataclass(frozen=True)
class Edge:
    src: int
    dst: int


@dataclass(frozen=True)
class Genome:
    nodes: Tuple[BlockNode, ...]
    edges: Tuple[Edge, ...]
    inheritance_mode: Literal["darwinian", "lamarckian", "hybrid"] = "darwinian"
    fast_mode: Literal["F1_grad", "F2_hebbian", "F3_in_context"] = "F3_in_context"

    def node_map(self) -> Dict[int, BlockNode]:
        return {n.node_id: n for n in self.nodes}

    def has_valid_cycles(self) -> bool:
        """Reject any directed cycle that does not pass through a Memory/Core block."""
        nmap = self.node_map()
        adj: Dict[int, List[int]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src in nmap and e.dst in nmap:
                # Edges leaving Memory/Core act as state-delayed links (break synchronous cycle)
                if nmap[e.src].block_type != "Memory/Core":
                    adj[e.src].append(e.dst)

        # Kahn's topological sort on the synchronous subgraph
        indeg = {u: 0 for u in adj}
        for u, vs in adj.items():
            for v in vs:
                indeg[v] += 1
        queue = [u for u, d in indeg.items() if d == 0]
        visited = 0
        while queue:
            u = queue.pop()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return visited == len(adj)


def minimal_arm_m_genome() -> Genome:
    """Arm M minimal seed genome: Sense -> CfC Memory/Core -> Act (F3 in-context)."""
    return Genome(
        nodes=(
            BlockNode(0, "Sense", "linear", 16, 1.0, 0.0, 0.0),
            BlockNode(1, "Memory/Core", "cfc", 16, 1.0, 0.0, 0.0),
            BlockNode(2, "Act", "linear", 16, 1.0, 0.0, 0.0),
        ),
        edges=(Edge(0, 1), Edge(1, 2), Edge(1, 1)),
        inheritance_mode="darwinian",
        fast_mode="F3_in_context",
    )


def mutate_genome(genome: Genome, rng: np.random.Generator, max_nodes: int = 8) -> Genome:
    """Apply a random valid mutation, falling back to parent if cycle check fails."""
    nodes = list(genome.nodes)
    edges = list(genome.edges)
    op = rng.choice(["perturb", "swap_impl", "add_core", "rewire"])

    if op == "perturb" and nodes:
        i = int(rng.integers(0, len(nodes)))
        n = nodes[i]
        nodes[i] = replace(
            n,
            width=int(np.clip(n.width + int(rng.choice([-4, 0, 4])), 8, 48)),
            time_constant=float(np.clip(n.time_constant * np.exp(rng.normal(0.0, 0.25)), 0.1, 10.0)),
            lr=float(np.clip(n.lr + rng.normal(0.0, 0.005), 0.0, 0.05)),
            plasticity_coef=float(np.clip(n.plasticity_coef + rng.normal(0.0, 0.05), 0.0, 0.5)),
        )
    elif op == "swap_impl":
        cores = [i for i, n in enumerate(nodes) if n.block_type == "Memory/Core"]
        if cores:
            i = int(rng.choice(cores))
            n = nodes[i]
            nodes[i] = replace(n, impl=str(rng.choice(CORE_IMPLS)))
    elif op == "add_core" and len(nodes) < max_nodes:
        new_id = max(n.node_id for n in nodes) + 1
        nodes.append(
            BlockNode(
                new_id,
                "Memory/Core",
                str(rng.choice(CORE_IMPLS)),
                int(rng.choice([12, 16, 24])),
                float(np.exp(rng.uniform(-1.0, 1.0))),
                0.005,
                0.05,
            )
        )
        edges.append(Edge(0, new_id))
        edges.append(Edge(new_id, 2))
    elif op == "rewire" and len(nodes) >= 2:
        src = int(rng.choice([n.node_id for n in nodes if n.block_type != "Act"]))
        dst = int(rng.choice([n.node_id for n in nodes if n.block_type != "Sense"]))
        cand = Edge(src, dst)
        if cand not in edges:
            edges.append(cand)

    child = Genome(
        nodes=tuple(nodes),
        edges=tuple(edges),
        inheritance_mode=genome.inheritance_mode,
        fast_mode=genome.fast_mode,
    )
    return child if child.has_valid_cycles() else genome


class MAPElitesArchive:
    """Minimal quality-diversity archive indexed by (complexity_bin, adaptability_bin)."""

    def __init__(self, bins_x: int = 5, bins_y: int = 5):
        self.bins_x = bins_x
        self.bins_y = bins_y
        self.grid: Dict[Tuple[int, int], Tuple[float, Genome]] = {}

    def insert(self, genome: Genome, score: float, desc_x: float, desc_y: float) -> bool:
        bx = int(np.clip(int(desc_x * self.bins_x), 0, self.bins_x - 1))
        by = int(np.clip(int(desc_y * self.bins_y), 0, self.bins_y - 1))
        key = (bx, by)
        if key not in self.grid or score > self.grid[key][0]:
            self.grid[key] = (score, genome)
            return True
        return False

    def coverage(self) -> float:
        return len(self.grid) / float(self.bins_x * self.bins_y)

    def sample_parent(self, rng: np.random.Generator) -> Genome:
        keys = list(self.grid.keys())
        return self.grid[keys[int(rng.integers(0, len(keys)))]][1]
