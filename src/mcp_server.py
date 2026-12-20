"""Zero-extra-dependency stdio Model Context Protocol (MCP) server for RIS.

Exposes Relational Identity Structure (RIS) entity-resolution graphs over
newline-delimited JSON-RPC 2.0 stdio to any MCP client (Claude Desktop, Cursor,
Windsurf, Codex, etc.), with optional atomic JSON state persistence.

Run:
    ris-mcp --state-path ~/.ris/graph.json
    # or from a repository checkout:
    python -m src.mcp_server --state-path ~/.ris/graph.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .relational_identity import RelationalIdentityStructure

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "ris-mcp"
SERVER_VERSION = "2.2.0"


def _require_int(args: dict[str, Any], key: str) -> int:
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{key}' must be an integer")
    return value


def _require_non_empty_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{key}' must be a non-empty string")
    return value.strip()


def _optional_float(args: dict[str, Any], key: str, default: float) -> float:
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{key}' must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"'{key}' must be a finite number")
    return result


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "insert_entity",
            "description": (
                "Insert a typed entity node into the Relational Identity Structure (RIS) graph. "
                "Every node carries a mandatory 'type' used to enforce same-type merge safety."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity_type": {
                        "type": "string",
                        "description": "Semantic entity type (e.g. 'person', 'email', 'phone', 'organization', 'record').",
                    },
                    "attributes": {
                        "type": "object",
                        "description": "Optional JSON metadata attributes for the entity (e.g. {'name': 'Alice Rossi'}).",
                    },
                },
                "required": ["entity_type"],
            },
        },
        {
            "name": "connect_entities",
            "description": (
                "Add or update an undirected weighted typed relation between two entities, "
                "recomputing their relational hash signatures and optionally triggering automatic merge "
                "when auto_merge is enabled and similarity exceeds merge_threshold."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_id": {
                        "type": "integer",
                        "description": "ID of the first entity node (aliases are resolved automatically).",
                    },
                    "target_id": {
                        "type": "integer",
                        "description": "ID of the second entity node (aliases are resolved automatically).",
                    },
                    "relation_type": {
                        "type": "string",
                        "description": "Relation label (e.g. 'has_email', 'has_phone', 'works_at').",
                    },
                    "weight": {
                        "type": "number",
                        "description": "Positive relation weight (default: 1.0).",
                        "default": 1.0,
                    },
                },
                "required": ["source_id", "target_id", "relation_type"],
            },
        },
        {
            "name": "disconnect_entities",
            "description": (
                "Remove an undirected relation between two entities and recompute their relational signatures."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_id": {
                        "type": "integer",
                        "description": "ID of the first entity node.",
                    },
                    "target_id": {
                        "type": "integer",
                        "description": "ID of the second entity node.",
                    },
                },
                "required": ["source_id", "target_id"],
            },
        },
        {
            "name": "find_similar",
            "description": (
                "Retrieve the top-k active entities whose relational signatures have the highest "
                "cosine similarity to a target entity."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "integer",
                        "description": "Target entity node ID (aliases are resolved automatically).",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of similar entities to return (1-100, default: 5).",
                        "default": 5,
                    },
                    "same_type_only": {
                        "type": "boolean",
                        "description": "If true, restrict candidates to entities sharing the same entity type.",
                        "default": False,
                    },
                },
                "required": ["node_id"],
            },
        },
        {
            "name": "compare_entities",
            "description": (
                "Compute exact relational-signature cosine similarity between two entities and report "
                "whether they satisfy RIS merge preconditions (same type, >=2 relations each, above threshold)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_a": {
                        "type": "integer",
                        "description": "First entity node ID.",
                    },
                    "node_b": {
                        "type": "integer",
                        "description": "Second entity node ID.",
                    },
                },
                "required": ["node_a", "node_b"],
            },
        },
        {
            "name": "merge_entities",
            "description": (
                "Explicitly attempt to merge secondary_id into primary_id if they satisfy RIS safety checks "
                "(same type, both have >=2 relations, and signature cosine similarity > merge_threshold). "
                "Note: merges are irreversible."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "primary_id": {
                        "type": "integer",
                        "description": "Surviving entity node ID.",
                    },
                    "secondary_id": {
                        "type": "integer",
                        "description": "Entity node ID to merge into primary_id.",
                    },
                },
                "required": ["primary_id", "secondary_id"],
            },
        },
        {
            "name": "inspect_entity",
            "description": (
                "Resolve aliases for an entity ID and inspect its metadata, active weighted relations, "
                "signature norm, and merged alias IDs."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "integer",
                        "description": "Entity node ID to inspect.",
                    },
                },
                "required": ["node_id"],
            },
        },
        {
            "name": "graph_stats",
            "description": (
                "Return summary statistics and configuration of the active RIS entity-resolution graph."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
            },
        },
    ]


class RelationalIdentityMCPServer:
    """In-process JSON-RPC 2.0 MCP server backed by RelationalIdentityStructure."""

    def __init__(
        self,
        *,
        embedding_dim: int = 64,
        merge_threshold: float = 0.99,
        auto_merge: bool = True,
        merge_weight_strategy: str = "sum",
        state_path: str | Path | None = None,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if not math.isfinite(merge_threshold) or not (-1.0 <= merge_threshold <= 1.0):
            raise ValueError("merge_threshold must be between -1.0 and 1.0")

        self.state_path: Path | None = Path(state_path).expanduser() if state_path else None
        self._lock = threading.RLock()
        self.ris = RelationalIdentityStructure(
            embedding_dim=embedding_dim,
            merge_threshold=merge_threshold,
            verbose=False,
            auto_merge=auto_merge,
            merge_weight_strategy=merge_weight_strategy,
        )
        if self.state_path is not None and self.state_path.exists():
            self.ris.load(str(self.state_path))

    def _persist(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ris_state_",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        os.close(fd)
        try:
            self.ris.save(tmp_name)
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _resolve_existing(self, node_id: int) -> int:
        resolved = self.ris._resolve_alias(node_id)
        if resolved not in self.ris.nodes:
            raise ValueError(f"Unknown entity node_id: {node_id}")
        return resolved

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments or {}
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be a JSON object")

        with self._lock:
            if name == "insert_entity":
                entity_type = _require_non_empty_str(args, "entity_type")
                raw_attrs = args.get("attributes")
                if raw_attrs is None:
                    data: dict[str, Any] = {}
                elif isinstance(raw_attrs, dict):
                    data = dict(raw_attrs)
                else:
                    raise ValueError("'attributes' must be a JSON object")
                data["type"] = entity_type
                node_id = self.ris.insert(data=data)
                self._persist()
                return {
                    "node_id": node_id,
                    "resolved_id": node_id,
                    "data": data,
                    "active_nodes": len(self.ris.nodes),
                }

            if name == "connect_entities":
                source_in = _require_int(args, "source_id")
                target_in = _require_int(args, "target_id")
                relation_type = _require_non_empty_str(args, "relation_type")
                weight = _optional_float(args, "weight", 1.0)
                if weight <= 0.0:
                    raise ValueError("'weight' must be positive")

                source_before = self._resolve_existing(source_in)
                target_before = self._resolve_existing(target_in)
                if source_before == target_before:
                    raise ValueError("Cannot connect an entity to itself")

                active_before = len(self.ris.nodes)
                self.ris.connect(source_before, target_before, relation_type, weight=weight)
                self._persist()

                source_after = self.ris._resolve_alias(source_in)
                target_after = self.ris._resolve_alias(target_in)
                active_after = len(self.ris.nodes)
                merged = active_after < active_before
                sim = (
                    1.0
                    if source_after == target_after
                    else round(self.ris.similarity(source_after, target_after), 6)
                )
                return {
                    "source_id": source_after,
                    "target_id": target_after,
                    "relation_type": relation_type,
                    "weight": weight,
                    "merged": merged,
                    "merges_triggered": active_before - active_after,
                    "similarity": sim,
                    "active_nodes": active_after,
                }

            if name == "disconnect_entities":
                source_in = _require_int(args, "source_id")
                target_in = _require_int(args, "target_id")
                source = self._resolve_existing(source_in)
                target = self._resolve_existing(target_in)
                if source == target:
                    raise ValueError("source_id and target_id resolve to the same entity")

                existed = target in self.ris.nodes[source]["relations"]
                self.ris.disconnect(source, target)
                if existed:
                    self._persist()
                return {
                    "source_id": source,
                    "target_id": target,
                    "disconnected": existed,
                    "source_relation_count": len(self.ris.nodes[source]["relations"]),
                    "target_relation_count": len(self.ris.nodes[target]["relations"]),
                }

            if name == "find_similar":
                node_in = _require_int(args, "node_id")
                top_k = args.get("top_k", 5)
                if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 100):
                    raise ValueError("'top_k' must be an integer between 1 and 100")
                same_type_only = bool(args.get("same_type_only", False))

                resolved = self._resolve_existing(node_in)
                target_sig = self.ris.nodes[resolved]["signature"]
                target_norm = float(np.linalg.norm(target_sig))
                target_type = self.ris.nodes[resolved]["data"].get("type")

                matches: list[dict[str, Any]] = []
                if target_norm > 0.0:
                    if same_type_only:
                        scored: list[tuple[int, float]] = []
                        for other_id, other_node in self.ris.nodes.items():
                            if other_id == resolved:
                                continue
                            if other_node["data"].get("type") != target_type:
                                continue
                            other_sig = other_node["signature"]
                            other_norm = float(np.linalg.norm(other_sig))
                            if other_norm == 0.0:
                                continue
                            sim = float(np.dot(target_sig, other_sig) / (target_norm * other_norm))
                            scored.append((other_id, sim))
                        scored.sort(key=lambda item: item[1], reverse=True)
                        raw_matches = scored[:top_k]
                    else:
                        raw_matches = self.ris.who_am_i(resolved, top_k=top_k)

                    for other_id, sim in raw_matches:
                        other_node = self.ris.nodes.get(other_id)
                        if other_node is None:
                            continue
                        matches.append(
                            {
                                "node_id": int(other_id),
                                "similarity": round(float(sim), 6),
                                "data": other_node["data"],
                                "relation_count": len(other_node["relations"]),
                            }
                        )

                return {
                    "node_id": resolved,
                    "data": self.ris.nodes[resolved]["data"],
                    "same_type_only": same_type_only,
                    "matches": matches,
                }

            if name == "compare_entities":
                node_a_in = _require_int(args, "node_a")
                node_b_in = _require_int(args, "node_b")
                node_a = self._resolve_existing(node_a_in)
                node_b = self._resolve_existing(node_b_in)
                if node_a == node_b:
                    return {
                        "node_a": node_a,
                        "node_b": node_b,
                        "same_entity": True,
                        "similarity": 1.0,
                        "can_merge": False,
                        "above_threshold": True,
                        "merge_threshold": self.ris.merge_threshold,
                    }

                sim = float(self.ris.similarity(node_a, node_b))
                can_merge = self.ris._can_merge(node_a, node_b)
                return {
                    "node_a": node_a,
                    "node_b": node_b,
                    "same_entity": False,
                    "similarity": round(sim, 6),
                    "can_merge": can_merge,
                    "above_threshold": sim > self.ris.merge_threshold,
                    "merge_threshold": self.ris.merge_threshold,
                }

            if name == "merge_entities":
                primary_in = _require_int(args, "primary_id")
                secondary_in = _require_int(args, "secondary_id")
                primary = self._resolve_existing(primary_in)
                secondary = self._resolve_existing(secondary_in)

                sim_before = 1.0 if primary == secondary else float(self.ris.similarity(primary, secondary))
                merged = self.ris.merge_if_similar(primary, secondary)
                if merged:
                    self._persist()

                return {
                    "merged": merged,
                    "primary_id": self.ris._resolve_alias(primary_in),
                    "secondary_id": self.ris._resolve_alias(secondary_in),
                    "similarity": round(sim_before, 6),
                    "merge_threshold": self.ris.merge_threshold,
                    "active_nodes": len(self.ris.nodes),
                }

            if name == "inspect_entity":
                node_in = _require_int(args, "node_id")
                resolved = self._resolve_existing(node_in)
                node = self.ris.nodes[resolved]
                aliases_pointing = sorted(
                    alias_id
                    for alias_id in self.ris.aliases
                    if self.ris._resolve_alias(alias_id) == resolved
                )
                relations = [
                    {
                        "neighbor_id": int(nbr_id),
                        "relation_type": info["type"],
                        "weight": float(info["weight"]),
                        "neighbor_type": self.ris.nodes[nbr_id]["data"].get("type")
                        if nbr_id in self.ris.nodes
                        else None,
                    }
                    for nbr_id, info in sorted(node["relations"].items())
                ]
                return {
                    "requested_id": node_in,
                    "resolved_id": resolved,
                    "was_merged": node_in != resolved,
                    "data": node["data"],
                    "relations": relations,
                    "relation_count": len(relations),
                    "signature_norm": round(float(np.linalg.norm(node["signature"])), 6),
                    "aliases_pointing_here": aliases_pointing,
                }

            if name == "graph_stats":
                type_counts: dict[str, int] = {}
                total_degree = 0
                for node in self.ris.nodes.values():
                    entity_type = str(node["data"].get("type", "untyped"))
                    type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
                    total_degree += len(node["relations"])
                return {
                    "active_nodes": len(self.ris.nodes),
                    "alias_count": len(self.ris.aliases),
                    "total_edges": total_degree // 2,
                    "embedding_dim": self.ris.embedding_dim,
                    "merge_threshold": self.ris.merge_threshold,
                    "auto_merge": self.ris.auto_merge,
                    "merge_weight_strategy": self.ris.merge_weight_strategy,
                    "hnsw_enabled": self.ris.use_hnsw,
                    "state_path": str(self.state_path) if self.state_path else None,
                    "entity_types": dict(sorted(type_counts.items())),
                }

            raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no reply per JSON-RPC 2.0.
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                client_version = params.get("protocolVersion") or PROTOCOL_VERSION
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": client_version,
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": SERVER_NAME,
                            "version": SERVER_VERSION,
                        },
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"tools": _tool_definitions()},
                }

            if method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments")
                try:
                    payload = self.call_tool(str(tool_name), tool_args)
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(payload, indent=2, sort_keys=True),
                                }
                            ],
                            "isError": False,
                        },
                    }
                except Exception as exc:  # noqa: BLE001
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    }

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC 2.0 MCP loop on stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err) + "\n")
                out_stream.flush()
                continue
            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ris-mcp",
        description="Stdio MCP server for Relational Identity Structure (RIS) entity resolution.",
    )
    parser.add_argument(
        "--state-path",
        default=os.environ.get("RIS_STATE_PATH"),
        help="Optional JSON file path for atomic persistence across restarts.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=int(os.environ.get("RIS_EMBEDDING_DIM", "64")),
        help="Relational signature embedding dimension (default: 64).",
    )
    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=float(os.environ.get("RIS_MERGE_THRESHOLD", "0.99")),
        help="Cosine similarity threshold for merging same-type nodes (default: 0.99).",
    )
    parser.add_argument(
        "--no-auto-merge",
        action="store_true",
        default=os.environ.get("RIS_AUTO_MERGE", "true").lower() in {"0", "false", "no"},
        help="Disable automatic merges on connect_entities (use merge_entities explicitly).",
    )
    parser.add_argument(
        "--merge-weight-strategy",
        default=os.environ.get("RIS_MERGE_WEIGHT_STRATEGY", "sum"),
        choices=["sum", "max"],
        help="How overlapping relation weights combine on merge (default: sum).",
    )
    args = parser.parse_args(argv)

    server = RelationalIdentityMCPServer(
        embedding_dim=args.embedding_dim,
        merge_threshold=args.merge_threshold,
        auto_merge=not args.no_auto_merge,
        merge_weight_strategy=args.merge_weight_strategy,
        state_path=args.state_path,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
