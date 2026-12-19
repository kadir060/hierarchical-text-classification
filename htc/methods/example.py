"""Deterministic interface demo for examples/toy only."""
from htc.datasets import Input, LabelPath, Node


def predict(item: Input, nodes: dict[int, Node]) -> list[LabelPath]:
    target = "Rovers" if "rover" in item.text.lower() else "Astronomy"
    node = next(n for n in nodes.values() if n.name == target)
    path = [node.id]
    while node.parents:
        node = nodes[node.parents[0]]
        path.append(node.id)
    return [tuple(reversed(path))]
