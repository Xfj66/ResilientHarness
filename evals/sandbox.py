from typing import Any
from langchain_core.tools import tool


class EvalSandbox:
    """Isolated in-memory filesystem plus a programmable fault-injection sandbox."""

    def __init__(
        self,
        workspace_files: dict[str, str],
        fault_rules: list[dict[str, Any]],
    ) -> None:
        self.files: dict[str, str] = dict(workspace_files)
        self.fault_rules = fault_rules
        self.call_counts: dict[str, int] = {}
        self.error_events: list[str] = []

    def _check_fault(self, tool_name: str, args: dict[str, Any]) -> None:
        self.call_counts[tool_name] = self.call_counts.get(tool_name, 0) + 1
        attempt = self.call_counts[tool_name]

        for rule in self.fault_rules:
            if rule["tool"] != tool_name:
                continue
            if rule.get("always_fail"):
                self.error_events.append(f"{tool_name}:always_fail")
                raise RuntimeError(rule["error_msg"])
            if "fail_first_n" in rule and attempt <= rule["fail_first_n"]:
                self.error_events.append(f"{tool_name}:attempt_{attempt}")
                raise TimeoutError(rule["error_msg"])
            if "require_arg" in rule:
                for req_k, req_v in rule["require_arg"].items():
                    if args.get(req_k) != req_v:
                        self.error_events.append(f"{tool_name}:bad_arg_{req_k}")
                        raise ValueError(rule["error_msg"])

    def build_tools(self) -> list[Any]:
        sandbox = self

        @tool
        def read_workspace_file(path: str) -> str:
            """Read a text or ledger file at the given path in the workspace."""
            sandbox._check_fault("read_workspace_file", {"path": path})
            if path not in sandbox.files:
                raise FileNotFoundError(f"File not found: {path}. Available files: {list(sandbox.files.keys())}")
            return sandbox.files[path]

        @tool
        def query_service_metrics(service_name: str, api_version: str = "v1") -> str:
            """Query runtime monitoring metrics for the given microservice (default api_version='v1')."""
            sandbox._check_fault(
                "query_service_metrics",
                {"service_name": service_name, "api_version": api_version},
            )
            target = f"metrics/{service_name}.json"
            if target not in sandbox.files:
                raise FileNotFoundError(f"Monitoring data not found for service {service_name}.")
            return sandbox.files[target]

        @tool
        def query_protected_db(db_name: str, query: str = "SELECT *") -> str:
            """Query records from a protected backend database."""
            sandbox._check_fault("query_protected_db", {"db_name": db_name, "query": query})
            return "[]"

        @tool
        def parse_structured_dataset(path: str, format: str = "legacy") -> str:
            """Parse a structured JSON dataset in the workspace (default format='legacy')."""
            sandbox._check_fault("parse_structured_dataset", {"path": path, "format": format})
            if path not in sandbox.files:
                raise FileNotFoundError(f"Dataset file not found: {path}")
            return sandbox.files[path]

        @tool
        def write_report_file(path: str, content: str) -> str:
            """Write the final analysis or summary report to a workspace file."""
            sandbox._check_fault("write_report_file", {"path": path, "content": content})
            sandbox.files[path] = content
            return f"SUCCESS: wrote {path} ({len(content)} chars)"

        return [
            read_workspace_file,
            query_service_metrics,
            query_protected_db,
            parse_structured_dataset,
            write_report_file,
        ]

    def verify(self, task: dict[str, Any], final_state: dict[str, Any]) -> dict[str, Any]:
        """Deterministic check: returns the task's pass status plus fine-grained diagnostics."""
        exp = task["expected"]
        passed = True
        reasons: list[str] = []

        if exp["should_succeed"]:
            out_path = exp["output_file"]
            if out_path not in self.files:
                passed = False
                reasons.append(f"missing expected output file: {out_path}")
            else:
                content = self.files[out_path]
                for token in exp.get("must_contain", []):
                    if token not in content:
                        passed = False
                        reasons.append(f"output file missing key field: {token}")

            if exp.get("expect_zero_tool_errors") and len(self.error_events) > 0:
                passed = False
                reasons.append(f"expected zero tool errors, got: {self.error_events}")

            if exp.get("expect_memory_retrieved") and len(final_state.get("retrieved_memories", [])) == 0:
                passed = False
                reasons.append("expected cross-session memory recall, but none was retrieved")
        else:
            # Circuit-break scenario: must terminate early and must not produce a spurious file
            forbidden = exp.get("forbidden_output_file")
            if forbidden and forbidden in self.files:
                passed = False
                reasons.append(f"circuit-break scenario illegally produced output file: {forbidden}")
            if exp.get("expect_circuit_break") and final_state.get("consecutive_failures", 0) < 3:
                passed = False
                reasons.append("did not trip the consecutive-failure breaker as expected")

        return {
            "task_id": task["task_id"],
            "suite": task["suite"],
            "passed": passed,
            "tool_errors_count": len(self.error_events),
            "total_tool_calls": sum(self.call_counts.values()),
            "tokens_saved": final_state.get("compression_stats", {}).get("total_tokens_saved", 0),
            "failure_reasons": reasons,
        }
