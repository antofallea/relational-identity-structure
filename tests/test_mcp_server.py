"""Unit and stdio subprocess integration tests for the RIS MCP server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.mcp_server import RelationalIdentityMCPServer


class TestRelationalIdentityMCPServer(unittest.TestCase):
    def test_initialize_ping_and_tools_list(self) -> None:
        server = RelationalIdentityMCPServer()

        init = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        self.assertIsNotNone(init)
        assert init is not None
        self.assertEqual(init["result"]["serverInfo"]["name"], "ris-mcp")
        self.assertIn("tools", init["result"]["capabilities"])

        # Notifications produce no response.
        self.assertIsNone(
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

        ping = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(ping, {"jsonrpc": "2.0", "id": 2, "result": {}})

        listed = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert listed is not None
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "insert_entity",
                "connect_entities",
                "disconnect_entities",
                "find_similar",
                "compare_entities",
                "merge_entities",
                "inspect_entity",
                "graph_stats",
            },
        )

    def test_auto_merge_and_alias_resolution(self) -> None:
        server = RelationalIdentityMCPServer(embedding_dim=64, merge_threshold=0.99, auto_merge=True)

        email = server.call_tool(
            "insert_entity",
            {"entity_type": "email", "attributes": {"value": "shared@example.com"}},
        )["node_id"]
        phone = server.call_tool(
            "insert_entity",
            {"entity_type": "phone", "attributes": {"value": "+39 333 1234567"}},
        )["node_id"]
        alice = server.call_tool(
            "insert_entity",
            {"entity_type": "person", "attributes": {"name": "Alice Rossi"}},
        )["node_id"]
        charlie = server.call_tool(
            "insert_entity",
            {"entity_type": "person", "attributes": {"name": "Charlie Brown"}},
        )["node_id"]

        server.call_tool(
            "connect_entities",
            {"source_id": alice, "target_id": email, "relation_type": "has_email"},
        )
        server.call_tool(
            "connect_entities",
            {"source_id": alice, "target_id": phone, "relation_type": "has_phone"},
        )
        server.call_tool(
            "connect_entities",
            {"source_id": charlie, "target_id": phone, "relation_type": "has_phone"},
        )
        final_conn = server.call_tool(
            "connect_entities",
            {"source_id": charlie, "target_id": email, "relation_type": "has_email"},
        )
        self.assertTrue(final_conn["merged"])
        self.assertEqual(final_conn["active_nodes"], 3)

        inspected_alice = server.call_tool("inspect_entity", {"node_id": alice})
        inspected_charlie = server.call_tool("inspect_entity", {"node_id": charlie})
        self.assertEqual(inspected_alice["resolved_id"], inspected_charlie["resolved_id"])

        compared = server.call_tool("compare_entities", {"node_a": alice, "node_b": charlie})
        self.assertTrue(compared["same_entity"])
        self.assertEqual(compared["similarity"], 1.0)

    def test_explicit_merge_find_similar_disconnect_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state" / "ris_graph.json"
            server = RelationalIdentityMCPServer(
                embedding_dim=64,
                merge_threshold=0.95,
                auto_merge=False,
                merge_weight_strategy="sum",
                state_path=state_file,
            )

            t1 = server.call_tool("insert_entity", {"entity_type": "token", "attributes": {"v": "a"}})["node_id"]
            t2 = server.call_tool("insert_entity", {"entity_type": "token", "attributes": {"v": "b"}})["node_id"]
            r1 = server.call_tool("insert_entity", {"entity_type": "record", "attributes": {"name": "R1"}})["node_id"]
            r2 = server.call_tool("insert_entity", {"entity_type": "record", "attributes": {"name": "R2"}})["node_id"]

            for rec in (r1, r2):
                server.call_tool("connect_entities", {"source_id": rec, "target_id": t1, "relation_type": "tok", "weight": 2.0})
                server.call_tool("connect_entities", {"source_id": rec, "target_id": t2, "relation_type": "tok", "weight": 1.5})

            similar = server.call_tool(
                "find_similar", {"node_id": r1, "top_k": 5, "same_type_only": True}
            )
            self.assertEqual(len(similar["matches"]), 1)
            self.assertEqual(similar["matches"][0]["node_id"], r2)
            self.assertGreater(similar["matches"][0]["similarity"], 0.99)

            cmp_before = server.call_tool("compare_entities", {"node_a": r1, "node_b": r2})
            self.assertTrue(cmp_before["can_merge"])
            self.assertTrue(cmp_before["above_threshold"])

            merged = server.call_tool("merge_entities", {"primary_id": r1, "secondary_id": r2})
            self.assertTrue(merged["merged"])
            self.assertEqual(merged["active_nodes"], 3)

            # Sum strategy preserves summed edge weight (2.0 + 2.0 = 4.0)
            inspected = server.call_tool("inspect_entity", {"node_id": r1})
            weights_by_nbr = {rel["neighbor_id"]: rel["weight"] for rel in inspected["relations"]}
            self.assertAlmostEqual(weights_by_nbr[t1], 4.0)
            self.assertAlmostEqual(weights_by_nbr[t2], 3.0)

            # Disconnect one edge and verify persistence across restart
            disc = server.call_tool("disconnect_entities", {"source_id": r1, "target_id": t2})
            self.assertTrue(disc["disconnected"])
            self.assertEqual(disc["source_relation_count"], 1)

            reloaded = RelationalIdentityMCPServer(state_path=state_file)
            stats = reloaded.call_tool("graph_stats", {})
            self.assertEqual(stats["active_nodes"], 3)
            self.assertEqual(stats["alias_count"], 1)
            self.assertEqual(stats["total_edges"], 1)
            self.assertEqual(stats["entity_types"], {"record": 1, "token": 2})

    def test_validation_errors(self) -> None:
        server = RelationalIdentityMCPServer()
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "inspect_entity", "arguments": {"node_id": 999}},
            }
        )
        assert resp is not None
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("Unknown entity", resp["result"]["content"][0]["text"])

        bad_bool = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "inspect_entity", "arguments": {"node_id": True}},
            }
        )
        assert bad_bool is not None
        self.assertTrue(bad_bool["result"]["isError"])

        unknown_method = server.handle_message({"jsonrpc": "2.0", "id": 11, "method": "nope"})
        assert unknown_method is not None
        self.assertEqual(unknown_method["error"]["code"], -32601)

    def test_stdio_subprocess_roundtrip_clean_stdout(self) -> None:
        """Verify real stdio framing contains ONLY valid JSON-RPC frames on stdout."""
        repo_root = Path(__file__).resolve().parents[1]
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "insert_entity",
                    "arguments": {"entity_type": "person", "attributes": {"name": "Ada"}},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "graph_stats", "arguments": {}},
            },
        ]
        stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "src.mcp_server"],
            input=stdin_payload,
            text=True,
            capture_output=True,
            cwd=str(repo_root),
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        # 4 responses (notification produces no output)
        self.assertEqual(len(lines), 4, msg=f"stdout={proc.stdout!r}")
        responses = [json.loads(ln) for ln in lines]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4])
        stats_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        self.assertEqual(stats_payload["active_nodes"], 1)
        self.assertEqual(stats_payload["entity_types"], {"person": 1})


if __name__ == "__main__":
    unittest.main()
