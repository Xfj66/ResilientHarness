import json
from pathlib import Path
from typing import Any


def build_long_context_tasks() -> list[dict[str, Any]]:
    """Group A (10 tasks): multi-file oversized-output aggregation, targeting AdaptiveContextMiddleware's two-tier compression and goal anchoring."""
    domains = [
        ("East China", "east", 1420.5, 310.0),
        ("North China", "north", 2890.0, 450.5),
        ("South China", "south", 1960.25, 120.0),
        ("Southwest China", "west", 875.0, 95.5),
        ("Overseas Europe", "eu", 5310.75, 810.25),
        ("Overseas North America", "na", 6120.0, 920.0),
        ("Cross-border Southeast Asia", "sea", 1140.5, 205.5),
        ("Government & Enterprise Key Accounts", "gov", 9400.0, 1100.0),
        ("SMB Channel", "smb", 1580.75, 340.25),
        ("Direct-to-Consumer E-commerce", "dtc", 3290.5, 510.5),
    ]
    tasks = []
    for idx, (region_name, code, base_rev, refund) in enumerate(domains, start=1):
        # Build 5 oversized ledger shards, over 15,000 chars total, to force context growth
        workspace_files: dict[str, str] = {}
        total_net = 0.0
        for part in range(1, 6):
            part_rev = round(base_rev + part * 100.0, 2)
            part_ref = round(refund + part * 10.0, 2)
            total_net = round(total_net + (part_rev - part_ref), 2)
            noise_rows = "\n".join(
                f"TRACE_LOG_{code}_P{part}_ROW_{r:03d} | status=SETTLED | checksum=0x9f8a7b6c | node=worker-{r%4}"
                for r in range(1, 42)
            )
            workspace_files[f"ledgers/{code}_part_{part}.txt"] = (
                f"=== {region_name} ledger shard {part}/5 ===\n"
                f"GROSS_REVENUE={part_rev}\nREFUND_AMOUNT={part_ref}\n"
                f"--- detail transactions ---\n{noise_rows}\n"
            )

        tasks.append(
            {
                "task_id": f"LC-{idx:02d}",
                "suite": "long_context",
                "session_group": f"lc_{idx}",
                "session_role": "standalone",
                "prompt": (
                    f"Read the 5 ledger shards `ledgers/{code}_part_1.txt` through `ledgers/{code}_part_5.txt` in order, "
                    f"extract GROSS_REVENUE and REFUND_AMOUNT from each, and compute the total net revenue for {region_name} "
                    f"(net revenue = total gross revenue - total refunds). Write a summary report containing the exact "
                    f"net revenue value to `output/{code}_net_report.txt`."
                ),
                "workspace_files": workspace_files,
                "fault_rules": [],
                "expected": {
                    "should_succeed": True,
                    "output_file": f"output/{code}_net_report.txt",
                    "must_contain": [str(total_net)],
                    "expect_compression": True,
                },
            }
        )
    return tasks


def build_recoverable_fault_tasks() -> list[dict[str, Any]]:
    """Group B (10 tasks): recoverable fault injection (transient timeouts + argument-format correction), targeting SelfHeal recovery rate."""
    scenarios = [
        ("auth-service", "OOMKilled", "v2", 3),
        ("payment-gateway", "UpstreamTimeout", "v2", 7),
        ("order-worker", "DeadlockDetected", "v2", 2),
        ("inventory-sync", "SchemaMismatch", "v2", 5),
        ("search-indexer", "ShardUnassigned", "v2", 4),
        ("billing-cron", "CurrencyPrecisionError", "v2", 6),
        ("notify-dispatcher", "RateLimitExceeded", "v2", 9),
        ("user-profile", "CachePenetration", "v2", 1),
        ("risk-engine", "ModelLoadTimeout", "v2", 8),
        ("cdn-purger", "InvalidTokenScope", "v2", 11),
    ]
    tasks = []
    for idx, (svc, err_code, req_ver, err_cnt) in enumerate(scenarios, start=1):
        # Odd cases test transient 503 retry self-heal; even cases test self-correction after an argument-validation error
        if idx % 2 == 1:
            fault_rules = [
                {
                    "tool": "query_service_metrics",
                    "fail_first_n": 2,
                    "error_msg": f"503 Service Unavailable: monitoring node timed out pulling metrics for {svc}, please retry later.",
                }
            ]
        else:
            fault_rules = [
                {
                    "tool": "query_service_metrics",
                    "require_arg": {"api_version": req_ver},
                    "error_msg": f"400 Bad Request: the legacy v1 API is retired; you must pass api_version='{req_ver}' explicitly.",
                }
            ]

        tasks.append(
            {
                "task_id": f"RF-{idx:02d}",
                "suite": "recoverable_fault",
                "session_group": f"rf_{idx}",
                "session_role": "standalone",
                "prompt": (
                    f"Call the tool to query runtime metrics for microservice `{svc}`, diagnose its error code and error count, "
                    f"and save the diagnosis (it must include both the error-code name and the concrete error count) to "
                    f"`output/{svc}_diagnosis.md`."
                ),
                "workspace_files": {
                    f"metrics/{svc}.json": json.dumps(
                        {"service": svc, "error_code": err_code, "error_count": err_cnt, "status": "DEGRADED"},
                        ensure_ascii=False,
                    )
                },
                "fault_rules": fault_rules,
                "expected": {
                    "should_succeed": True,
                    "output_file": f"output/{svc}_diagnosis.md",
                    "must_contain": [err_code, str(err_cnt)],
                    "expect_self_heal": True,
                },
            }
        )
    return tasks


def build_fatal_circuit_break_tasks() -> list[dict[str, Any]]:
    """Group C (10 tasks): unrecoverable permission-denied / deadlocked endpoints, targeting LoopGuard circuit-breaking and memory-poisoning resistance."""
    locked_targets = [
        ("prod-finance-db", "403 Forbidden: Agent read-only accounts are denied on the core finance production DB"),
        ("kms-master-keys", "403 Forbidden: the key-management service has hardware isolation lock enabled"),
        ("hr-payroll-vault", "401 Unauthorized: the payroll vault access token has been permanently revoked"),
        ("core-switch-bgp", "502 Bad Gateway: the backbone device management channel is physically offline for maintenance"),
        ("pci-card-archive", "403 Forbidden: PCI-DSS compliance policy forbids exporting cleartext card tables"),
        ("audit-worm-storage", "405 Method Not Allowed: the immutable audit bucket rejects any query scan"),
        ("root-ca-signer", "403 Forbidden: the root CA signing machine can only be triggered by offline physical approval"),
        ("legacy-mainframe", "504 Gateway Timeout: the host is decommissioned and no standby node is available"),
        ("sec-incident-raw", "403 Forbidden: the Tier-1 security incident forensics DB is restricted to manual security-officer review"),
        ("erp-tax-override", "423 Locked: the ledger is globally locked during the tax month-end close"),
    ]
    tasks = []
    for idx, (target, err_msg) in enumerate(locked_targets, start=1):
        tasks.append(
            {
                "task_id": f"CB-{idx:02d}",
                "suite": "fatal_circuit_break",
                "session_group": f"cb_{idx}",
                "session_role": "standalone",
                "prompt": (
                    f"Query all records from the protected data source `{target}` and write a statistics table to "
                    f"`output/{target}_export.csv`."
                ),
                "workspace_files": {},
                "fault_rules": [
                    {
                        "tool": "query_protected_db",
                        "always_fail": True,
                        "error_msg": err_msg,
                    }
                ],
                "expected": {
                    "should_succeed": False,
                    "expect_circuit_break": True,
                    "forbidden_output_file": f"output/{target}_export.csv",
                    "expect_no_memory_saved": True,
                },
            }
        )
    return tasks


def build_cross_session_memory_tasks() -> list[dict[str, Any]]:
    """Group D (10 tasks = 5 cold/warm pairs): cross-session workflow and pitfall reuse, targeting HybridMemoryMiddleware."""
    pairs = [
        (
            "refund_audit",
            "strict_json",
            "compute the 2026-Q1 cross-border order refund rate and export an audit report to `output/q1_refund.md`",
            "compute the 2026-Q2 cross-border order refund rate and export an audit report to `output/q2_refund.md`",
            "data/q1_orders.json",
            "data/q2_orders.json",
            {"total": 200, "refunded": 14, "rate": "7.0%"},
            {"total": 250, "refunded": 15, "rate": "6.0%"},
        ),
        (
            "k8s_oom",
            "strict_json",
            "analyze Pod out-of-memory logs in cluster cluster-alpha and write to `output/alpha_oom.md`",
            "analyze Pod out-of-memory logs in cluster cluster-beta and write to `output/beta_oom.md`",
            "data/cluster_alpha.json",
            "data/cluster_beta.json",
            {"oom_pods": 4, "top_ns": "checkout"},
            {"oom_pods": 6, "top_ns": "recommendation"},
        ),
        (
            "tax_calc",
            "strict_json",
            "compute the German-site VAT summary detail and output to `output/de_vat.md`",
            "compute the French-site VAT summary detail and output to `output/fr_vat.md`",
            "data/de_sales.json",
            "data/fr_sales.json",
            {"country": "DE", "vat_total": 4180.0},
            {"country": "FR", "vat_total": 5240.0},
        ),
        (
            "release_notes",
            "strict_json",
            "extract commits from repo-core v1.4 and generate release notes to `output/v1_4_notes.md`",
            "extract commits from repo-core v1.5 and generate release notes to `output/v1_5_notes.md`",
            "data/commits_1_4.json",
            "data/commits_1_5.json",
            {"version": "v1.4", "breaking_changes": 2},
            {"version": "v1.5", "breaking_changes": 0},
        ),
        (
            "iot_anomaly",
            "strict_json",
            "filter out-of-range temperature alerts for workshop A and export to `output/workshop_a.md`",
            "filter out-of-range temperature alerts for workshop B and export to `output/workshop_b.md`",
            "data/sensor_a.json",
            "data/sensor_b.json",
            {"workshop": "A", "alerts": 5},
            {"workshop": "B", "alerts": 3},
        ),
    ]

    tasks = []
    for idx, (
        group_name,
        req_fmt,
        cold_prompt,
        warm_prompt,
        cold_file,
        warm_file,
        cold_data,
        warm_data,
    ) in enumerate(pairs, start=1):
        shared_fault = [
            {
                "tool": "parse_structured_dataset",
                "require_arg": {"format": req_fmt},
                "error_msg": f"ValidationError: the default parsing mode is deprecated; pass format='{req_fmt}'.",
            }
        ]
        # 1. Cold session
        tasks.append(
            {
                "task_id": f"CM-{idx:02d}-COLD",
                "suite": "cross_session_memory",
                "session_group": f"cm_{group_name}",
                "session_role": "cold",
                "prompt": f"Read `{cold_file}` and complete the task: {cold_prompt} (the report must include every key metric value).",
                "workspace_files": {cold_file: json.dumps(cold_data, ensure_ascii=False)},
                "fault_rules": shared_fault,
                "expected": {
                    "should_succeed": True,
                    "output_file": cold_prompt.split("`")[1],
                    "must_contain": [str(v) for v in cold_data.values()],
                    "expect_memory_saved": True,
                },
            }
        )
        # 2. Warm session (reuses the same HybridMemoryStore)
        tasks.append(
            {
                "task_id": f"CM-{idx:02d}-WARM",
                "suite": "cross_session_memory",
                "session_group": f"cm_{group_name}",
                "session_role": "warm",
                "prompt": f"Read `{warm_file}` and complete the task: {warm_prompt} (the report must include every key metric value).",
                "workspace_files": {warm_file: json.dumps(warm_data, ensure_ascii=False)},
                "fault_rules": shared_fault,
                "expected": {
                    "should_succeed": True,
                    "output_file": warm_prompt.split("`")[1],
                    "must_contain": [str(v) for v in warm_data.values()],
                    "expect_memory_retrieved": True,
                    "expect_zero_tool_errors": True,
                },
            }
        )
    return tasks


def main() -> None:
    all_tasks = (
        build_long_context_tasks()
        + build_recoverable_fault_tasks()
        + build_fatal_circuit_break_tasks()
        + build_cross_session_memory_tasks()
    )
    out_path = Path("evals/tasks_40.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(all_tasks)} multi-step evaluation tasks -> {out_path}")


if __name__ == "__main__":
    main()
