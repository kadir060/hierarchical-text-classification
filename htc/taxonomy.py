"""Ordered hierarchy operations for trees and directed acyclic graphs."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    id: int
    name: str
    parents: tuple[int, ...]


class TaxonomyManager:
    """Keep level order independent from the sibling order used in prompts."""

    def __init__(self, nodes: dict[int, Node], child_order=None):
        self.nodes = dict(nodes)
        if not nodes:
            raise ValueError("Empty taxonomy")
        children = {key: [] for key in nodes}
        for key, node in nodes.items():
            if key != node.id or len(set(node.parents)) != len(node.parents):
                raise ValueError(f"Invalid node {key}")
            for parent in node.parents:
                if parent not in nodes:
                    raise ValueError(f"Unknown parent {parent}")
                children[parent].append(key)
        for key, order in (child_order or {}).items():
            if (key not in children or not isinstance(order, list)
                    or not all(type(i) is int for i in order)
                    or sorted(order) != sorted(children[key])):
                raise ValueError(f"Invalid child order for {key}")
            children[key] = order
        self._children = {k: tuple(v) for k, v in children.items()}
        self._roots = tuple(k for k, n in nodes.items() if not n.parents)
        # Propagate all possible depths without enumerating every path.
        pending = {k: len(n.parents) for k, n in nodes.items()}
        self._levels = {k: set() for k in nodes}
        queue = deque(self._roots)
        for k in queue:
            self._levels[k].add(1)
        while queue:
            key = queue.popleft()
            for child in self._children[key]:
                self._levels[child].update(d + 1 for d in self._levels[key])
                pending[child] -= 1
                if not pending[child]:
                    queue.append(child)
        if any(pending.values()):
            raise ValueError("Cycle in taxonomy")

    def get_roots(self):
        return self._roots

    def get_leaves(self):
        return tuple(k for k, children in self._children.items() if not children)

    def get_parents(self, key):
        return self.nodes[key].parents

    def get_children(self, key):
        return self._children[key]

    def get_ancestors(self, key):
        found = set()
        stack = list(self.get_parents(key))
        while stack:
            parent = stack.pop()
            if parent not in found:
                found.add(parent)
                stack.extend(self.get_parents(parent))
        return tuple(k for k in self.nodes if k in found)

    def get_paths(self, key):
        """Yield every root-to-key route in declared parent order."""
        stack = [(key,)]
        while stack:
            path = stack.pop()
            parents = self.get_parents(path[0])
            if not parents:
                yield path
            stack.extend((parent,) + path for parent in reversed(parents))

    def is_valid_path(self, path):
        return (bool(path) and all(type(k) is int and k in self.nodes for k in path)
                and path[0] in self._roots
                and all(a in self.get_parents(b) for a, b in zip(path, path[1:])))

    def get_labels_by_level(self, level):
        """Root level is 1. A shared node can occur at multiple levels."""
        return tuple(k for k, levels in self._levels.items() if level in levels)

    def get_max_depth(self):
        return max(max(levels) for levels in self._levels.values())

    def _walk(self, depth_first):
        queue = deque(self._roots)
        seen = set()
        while queue:
            key = queue.popleft()
            if key in seen:
                continue
            seen.add(key)
            yield key
            children = self.get_children(key)
            if depth_first:
                queue.extendleft(reversed(children))
            else:
                queue.extend(children)

    def to_bfs(self):
        return tuple(self._walk(False))

    def to_dfs(self):
        return tuple(self._walk(True))
