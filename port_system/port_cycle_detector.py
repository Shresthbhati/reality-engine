"""Port cycle detector: detects circular execution dependencies."""

from __future__ import annotations

from typing import Dict, List, Optional

from .port_registry import PortRegistry


class PortCycleDetector:
    """Detects circular execution dependencies in the adapter connection graph."""

    def __init__(self, registry: PortRegistry) -> None:
        self.registry = registry

    def has_cycle(self) -> bool:
        graph = self._build_graph()
        visited: Dict[str, int] = {}  # 0 = visiting, 1 = done

        def dfs(node: str) -> bool:
            visited[node] = 0
            for nxt in graph.get(node, []):
                state = visited.get(nxt)
                if state == 0:
                    return True
                if state is None and dfs(nxt):
                    return True
            visited[node] = 1
            return False

        for node in graph:
            if visited.get(node) is None and dfs(node):
                return True
        return False

    def _build_graph(self) -> Dict[str, List[str]]:
        graph: Dict[str, List[str]] = {}
        for port in self.registry.all():
            graph.setdefault(port.port_id, [])
            for target in port.connected_to:
                graph[port.port_id].append(target)
                graph.setdefault(target, [])
        return graph

    def cycle_nodes(self) -> Optional[List[str]]:
        """Return one cycle if present, else None."""
        graph = self._build_graph()
        color: Dict[str, int] = {}
        stack: List[str] = []

        def dfs(node: str) -> Optional[List[str]]:
            color[node] = 0
            stack.append(node)
            for nxt in graph.get(node, []):
                state = color.get(nxt)
                if state == 0:
                    start = stack.index(nxt)
                    return stack[start:]
                if state is None:
                    found = dfs(nxt)
                    if found is not None:
                        return found
            stack.pop()
            color[node] = 1
            return None

        for node in graph:
            if color.get(node) is None:
                found = dfs(node)
                if found is not None:
                    return found
        return None
