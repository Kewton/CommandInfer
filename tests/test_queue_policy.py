"""Tests for destination policy evaluation and the registry (Issue #50)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from commandinfer.config import ConfigError
from commandinfer.jobqueue.policy import (
    Destination,
    DestinationPolicyDecision,
    DestinationRegistry,
    authorize_destination,
    authorize_dynamic_destination,
    connection_target,
    evaluate_job_policy,
    filter_allowed_destinations,
    kev_enabled_from_env,
    load_destination_registry,
    resolve_import_policy,
    verify_connection_target,
    verify_dynamic_connection_target,
)
from commandinfer.jobqueue.store import PolicyViolationError, SqliteQueueStore

NOW = "2026-01-01T00:00:00Z"
SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64


def ts(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def destination_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "url": "https://api.example.com",
        "kind": "inference",
        "locality": "cloud",
        "owner": "admin",
        "route": "provider",
        "admin_verified_local": False,
        "allowed_ips": ["203.0.113.0/24"],
        "tls_identity": {"server_name": "api.example.com", "spki_sha256": "spki-abc"},
    }
    entry.update(overrides)
    return {key: value for key, value in entry.items() if value is not None}


def base_destinations() -> dict[str, dict[str, Any]]:
    return {
        "local-inference": destination_entry(
            url="http://127.0.0.1:8000",
            kind="inference",
            locality="local",
            route="direct",
            admin_verified_local=True,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
        "local-kev": destination_entry(
            url="http://host.docker.internal:9100",
            kind="kev",
            locality="local",
            route="proxy",
            admin_verified_local=True,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
        "cloud-inference": destination_entry(),
        "local-unverified": destination_entry(
            url="http://localhost:8100",
            kind="inference",
            locality="local",
            route="direct",
            admin_verified_local=False,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
        "local-provider-route": destination_entry(
            url="http://127.0.0.1:8200",
            kind="inference",
            locality="local",
            route="provider",
            admin_verified_local=True,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
        "execution-local": destination_entry(
            url="http://127.0.0.1:8300",
            kind="execution",
            locality="local",
            route="direct",
            admin_verified_local=True,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
        "delivery-local": destination_entry(
            url="http://127.0.0.1:8400",
            kind="delivery",
            locality="local",
            route="direct",
            admin_verified_local=True,
            allowed_ips=["127.0.0.1/32"],
            tls_identity=None,
        ),
    }


def write_registry(
    config_dir: Path,
    destinations: dict[str, dict[str, Any]] | None = None,
    *,
    version: int = 1,
) -> Path:
    payload = {
        "version": version,
        "destinations": base_destinations() if destinations is None else destinations,
    }
    path = config_dir / "destinations.yaml"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def config_dir(isolate_commandinfer_config_dir: Path) -> Path:
    return isolate_commandinfer_config_dir


def test_policy_modes_are_mixed_independently(config_dir: Path) -> None:
    write_registry(config_dir)
    registry = load_destination_registry(config_dir)
    assert registry.version == 1
    assert registry.approval_version == f"1:{registry.digest}"
    assert registry.digest == registry.digest.lower()
    assert len(registry.digest) == 64
    assert registry.get("local-inference") is not None
    assert registry.get("local-inference").url == "http://127.0.0.1:8000/v1"
    assert registry.get("cloud-inference").port == 443

    local_decision = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
    )
    assert local_decision.allowed is True
    assert local_decision.destination_ids == ("local-inference",)
    assert all(
        item.locality == "local" and item.admin_verified_local
        for item in local_decision.destinations
    )
    assert "cloud-inference" not in local_decision.destination_ids
    assert "local-unverified" not in local_decision.destination_ids
    assert "local-provider-route" not in local_decision.destination_ids

    local_all_kinds = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
        required_kinds=("inference", "execution", "delivery"),
    )
    assert local_all_kinds.allowed is True
    assert set(local_all_kinds.destination_ids) == {
        "delivery-local",
        "execution-local",
        "local-inference",
    }

    explicit_local = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=["local-inference"],
        destination_policy_version=None,
        registry=registry,
    )
    assert explicit_local.allowed is True
    assert explicit_local.destination_ids == ("local-inference",)
    for denied_ids in (["cloud-inference"], ["local-unverified"], ["local-provider-route"]):
        denied = evaluate_job_policy(
            data_policy="local_only",
            approved_destination_ids=denied_ids,
            destination_policy_version=None,
            registry=registry,
        )
        assert denied.allowed is False
        assert denied.destination_ids == ()

    approved = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["cloud-inference"],
        destination_policy_version=registry.approval_version,
        registry=registry,
    )
    assert approved.allowed is True
    assert approved.destination_ids == ("cloud-inference",)
    assert approved.destinations[0].id == "cloud-inference"

    approved_mixed = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["cloud-inference", "execution-local"],
        destination_policy_version=registry.approval_version,
        registry=registry,
        required_kinds=("inference", "execution"),
    )
    assert approved_mixed.allowed is True
    assert set(approved_mixed.destination_ids) == {"cloud-inference", "execution-local"}

    cloud = evaluate_job_policy(
        data_policy="cloud_allowed",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
    )
    assert cloud.allowed is True
    assert "cloud-inference" in cloud.destination_ids
    assert cloud.policy_version == registry.approval_version
    cloud_explicit = evaluate_job_policy(
        data_policy="cloud_allowed",
        approved_destination_ids=["cloud-inference"],
        destination_policy_version=None,
        registry=registry,
    )
    assert cloud_explicit.destination_ids == ("cloud-inference",)

    decisions = (local_decision, approved, cloud)
    assert all(isinstance(item, DestinationPolicyDecision) for item in decisions)
    assert "cloud-inference" not in local_decision.destination_ids
    assert approved.destination_ids == ("cloud-inference",)
    assert "cloud-inference" in cloud.destination_ids


def test_approved_endpoints_requires_version_and_list(config_dir: Path) -> None:
    write_registry(config_dir)
    registry = load_destination_registry(config_dir)
    cases = [
        {"approved_destination_ids": [], "destination_policy_version": registry.approval_version},
        {"approved_destination_ids": ["cloud-inference"], "destination_policy_version": None},
        {"approved_destination_ids": ["cloud-inference"], "destination_policy_version": "1:bad"},
        {
            "approved_destination_ids": ["unknown"],
            "destination_policy_version": registry.approval_version,
        },
        {"approved_destination_ids": "{", "destination_policy_version": registry.approval_version},
        {
            "approved_destination_ids": ["cloud-inference", "cloud-inference"],
            "destination_policy_version": registry.approval_version,
        },
    ]
    for case in cases:
        decision = evaluate_job_policy(data_policy="approved_endpoints", registry=registry, **case)
        assert decision.allowed is False
        assert decision.destination_ids == ()


def test_kev_is_checked_only_when_enabled(config_dir: Path) -> None:
    write_registry(config_dir)
    registry = load_destination_registry(config_dir)
    without_kev = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
        kev_enabled=False,
    )
    assert without_kev.allowed is True
    assert "local-kev" not in without_kev.destination_ids

    requested_kev_disabled = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
        kev_enabled=False,
        required_kinds=("inference", "kev"),
    )
    assert requested_kev_disabled.allowed is False
    assert "KEV_ENABLED" in (requested_kev_disabled.reason or "")

    with_kev = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
        kev_enabled=True,
    )
    assert with_kev.allowed is True
    assert "local-kev" in with_kev.destination_ids
    assert filter_allowed_destinations(with_kev, kind="kev", kev_enabled=True)[0].id == "local-kev"
    assert filter_allowed_destinations(with_kev, kind="kev", kev_enabled=False) == ()

    kev_destination = registry.get("local-kev")
    assert kev_destination is not None
    disabled_check = verify_connection_target(
        kev_destination,
        url="http://host.docker.internal:9100",
        port=9100,
        resolved_addresses=["127.0.0.1"],
        kev_enabled=False,
    )
    assert disabled_check.allowed is False
    enabled_check = verify_connection_target(
        kev_destination,
        url="http://host.docker.internal:9100",
        port=9100,
        resolved_addresses=["127.0.0.1"],
        kev_enabled=True,
    )
    assert enabled_check.allowed is True

    no_kev_registry = load_destination_registry(config_dir)
    write_registry(config_dir, {"local-inference": base_destinations()["local-inference"]})
    no_kev_registry = load_destination_registry(config_dir)
    denied = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=no_kev_registry,
        kev_enabled=True,
    )
    assert denied.allowed is False

    assert kev_enabled_from_env({}) is False
    for value in ("1", "true", "TRUE", "yes", "on"):
        assert kev_enabled_from_env({"KEV_ENABLED": value}) is True
    assert kev_enabled_from_env({"KEV_ENABLED": "0"}) is False


def test_import_policy_cannot_widen_local_only() -> None:
    assert resolve_import_policy(None) == "local_only"
    assert resolve_import_policy("local_only") == "local_only"
    assert resolve_import_policy(" local_only ") == "local_only"
    for widening in ("approved_endpoints", "cloud_allowed", "", 1):
        with pytest.raises(PolicyViolationError):
            resolve_import_policy(widening)
    with pytest.raises(PolicyViolationError):
        resolve_import_policy("cloud_allowed", cli_policy="cloud_allowed")
    with pytest.raises(PolicyViolationError):
        resolve_import_policy("approved_endpoints", cli_policy="cloud_allowed")
    assert resolve_import_policy(None, cli_policy="cloud_allowed") == "cloud_allowed"
    assert resolve_import_policy("local_only", cli_policy="approved_endpoints") == (
        "approved_endpoints"
    )
    with pytest.raises(ValueError):
        resolve_import_policy(None, cli_policy="bogus")


def test_changed_registry_requires_reapproval_even_at_same_version(config_dir: Path) -> None:
    write_registry(config_dir, {"cloud-inference": destination_entry()})
    registry_v1 = load_destination_registry(config_dir)
    approved = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["cloud-inference"],
        destination_policy_version=registry_v1.approval_version,
        registry=registry_v1,
    )
    assert approved.allowed is True

    variants = [
        destination_entry(url="https://api2.example.com"),
        destination_entry(owner="other-admin"),
        destination_entry(route="tunnel"),
    ]
    for variant in variants:
        write_registry(config_dir, {"cloud-inference": variant}, version=1)
        changed = load_destination_registry(config_dir)
        assert changed.version == 1
        assert changed.digest != registry_v1.digest
        stale = evaluate_job_policy(
            data_policy="approved_endpoints",
            approved_destination_ids=["cloud-inference"],
            destination_policy_version=registry_v1.approval_version,
            registry=changed,
        )
        assert stale.allowed is False
        assert "re-approval" in (stale.reason or "")
        fresh = evaluate_job_policy(
            data_policy="approved_endpoints",
            approved_destination_ids=["cloud-inference"],
            destination_policy_version=changed.approval_version,
            registry=changed,
        )
        assert fresh.allowed is True

    write_registry(config_dir, {"cloud-inference": destination_entry()}, version=2)
    bumped = load_destination_registry(config_dir)
    assert bumped.version == 2
    assert bumped.digest == registry_v1.digest
    stale_version = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["cloud-inference"],
        destination_policy_version=registry_v1.approval_version,
        registry=bumped,
    )
    assert stale_version.allowed is False


def test_unregistered_loopback_is_rejected(config_dir: Path) -> None:
    write_registry(
        config_dir,
        {
            "unverified-loopback": destination_entry(
                url="http://127.0.0.1:9999",
                kind="inference",
                locality="local",
                route="direct",
                admin_verified_local=False,
                allowed_ips=["127.0.0.1/32"],
                tls_identity=None,
            )
        },
    )
    registry = load_destination_registry(config_dir)
    assert (
        evaluate_job_policy(
            data_policy="local_only",
            approved_destination_ids=None,
            destination_policy_version=None,
            registry=registry,
        ).allowed
        is False
    )
    assert (
        evaluate_job_policy(
            data_policy="local_only",
            approved_destination_ids=["unverified-loopback"],
            destination_policy_version=None,
            registry=registry,
        ).allowed
        is False
    )
    assert (
        evaluate_job_policy(
            data_policy="local_only",
            approved_destination_ids=["127.0.0.1"],
            destination_policy_version=None,
            registry=registry,
        ).allowed
        is False
    )
    decision = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["127.0.0.1:9999"],
        destination_policy_version=registry.approval_version,
        registry=registry,
    )
    assert decision.allowed is False
    with pytest.raises(PolicyViolationError):
        authorize_destination(decision, "unverified-loopback", kind="inference")

    missing = load_destination_registry(config_dir / "missing")
    assert missing.version == 0
    assert missing.destinations == {}
    for policy in ("local_only", "approved_endpoints", "cloud_allowed"):
        denied = evaluate_job_policy(
            data_policy=policy,
            approved_destination_ids=["unverified-loopback"],
            destination_policy_version=missing.approval_version,
            registry=missing,
        )
        assert denied.allowed is False


def test_runtime_connection_target_matching(config_dir: Path) -> None:
    write_registry(config_dir)
    registry = load_destination_registry(config_dir)
    decision = evaluate_job_policy(
        data_policy="approved_endpoints",
        approved_destination_ids=["cloud-inference"],
        destination_policy_version=registry.approval_version,
        registry=registry,
    )
    destination = authorize_destination(decision, "cloud-inference", kind="inference")
    target = connection_target(destination)
    assert target.host == "api.example.com"
    assert target.port == 443
    assert target.url == "https://api.example.com/v1"
    assert target.allowed_ips == ("203.0.113.0/24",)
    assert target.tls_identity is not None
    assert target.tls_identity.spki_sha256 == "spki-abc"

    calls: list[str] = []

    def resolver(host: str) -> list[str]:
        calls.append(host)
        return ["203.0.113.5"]

    ok = verify_connection_target(
        destination,
        url="https://api.example.com",
        port=443,
        resolver=resolver,
        tls_server_name="API.EXAMPLE.COM",
        tls_spki_sha256="spki-abc",
    )
    assert ok.allowed is True
    assert calls == ["api.example.com"]

    bad_cases = [
        {"url": "https://api.example.com/other", "port": 443},
        {"url": "https://evil.example.com", "port": 443},
        {"url": "https://api.example.com", "port": 8443},
        {"url": "ftp://api.example.com", "port": 443},
        {
            "url": "https://api.example.com",
            "port": 443,
            "resolved_addresses": ["198.51.100.7"],
        },
        {
            "url": "https://api.example.com",
            "port": 443,
            "resolved_addresses": ["not-an-ip"],
        },
        {
            "url": "https://api.example.com",
            "port": 443,
            "resolved_addresses": ["203.0.113.5"],
            "tls_server_name": "other.example.com",
            "tls_spki_sha256": "spki-abc",
        },
        {
            "url": "https://api.example.com",
            "port": 443,
            "resolved_addresses": ["203.0.113.5"],
            "tls_server_name": "api.example.com",
            "tls_spki_sha256": "wrong",
        },
        {
            "url": "https://api.example.com",
            "port": 443,
            "resolved_addresses": ["203.0.113.5"],
        },
    ]
    for case in bad_cases:
        result = verify_connection_target(destination, **case)
        assert result.allowed is False
        assert result.reason

    local = registry.get("local-inference")
    assert local is not None
    local_ok = verify_connection_target(
        local,
        url="http://127.0.0.1:8000",
        port=8000,
        resolved_addresses=["127.0.0.1"],
    )
    assert local_ok.allowed is True
    local_bad_address = verify_connection_target(
        local,
        url="http://127.0.0.1:8000",
        port=8000,
        resolved_addresses=["10.0.0.1"],
    )
    assert local_bad_address.allowed is False

    with pytest.raises(PolicyViolationError):
        authorize_destination(decision, "local-inference", kind="inference")
    with pytest.raises(PolicyViolationError):
        authorize_destination(decision, "cloud-inference", kind="execution")
    assert filter_allowed_destinations(decision, kind="inference")[0].id == "cloud-inference"
    assert filter_allowed_destinations(decision, kind="execution") == ()


def test_registry_configuration_errors(config_dir: Path) -> None:
    path = config_dir / "destinations.yaml"

    path.write_text("version: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_destination_registry(config_dir)

    invalid_payloads: list[Any] = [
        {"version": 1, "destinations": {}, "extra": {}},
        {"destinations": {}},
        {"version": 0, "destinations": {}},
        {"version": True, "destinations": {}},
        {"version": 1, "destinations": []},
        {"version": 1, "destinations": {"bad": destination_entry(unknown=1)}},
        {
            "version": 1,
            "destinations": {"bad": {k: v for k, v in destination_entry().items() if k != "owner"}},
        },
        {"version": 1, "destinations": {"bad": destination_entry(kind="other")}},
        {"version": 1, "destinations": {"bad": destination_entry(locality="other")}},
        {"version": 1, "destinations": {"bad": destination_entry(route="other")}},
        {"version": 1, "destinations": {"bad": destination_entry(owner="  ")}},
        {"version": 1, "destinations": {"bad": destination_entry(admin_verified_local="true")}},
        {"version": 1, "destinations": {"bad": destination_entry(url="ftp://example.com")}},
        {"version": 1, "destinations": {"bad": destination_entry(url="http://example.com")}},
        {"version": 1, "destinations": {"bad": destination_entry(allowed_ips=[])}},
        {"version": 1, "destinations": {"bad": destination_entry(allowed_ips=["not-an-ip"])}},
        {
            "version": 1,
            "destinations": {"bad": destination_entry(tls_identity={"server_name": "x"})},
        },
        {
            "version": 1,
            "destinations": {
                "bad": destination_entry(
                    tls_identity={"server_name": "x", "spki_sha256": "y", "extra": "z"}
                )
            },
        },
        {"version": 1, "destinations": {" ": destination_entry()}},
    ]
    for payload in invalid_payloads:
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_destination_registry(config_dir)

    other = config_dir / "other.yaml"
    other.write_text(json.dumps({"version": 1, "destinations": {}}), encoding="utf-8")
    path.unlink()
    path.symlink_to(other)
    with pytest.raises(ConfigError):
        load_destination_registry(config_dir)


def test_retry_inherits_policy_and_rechecks_registry(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEV_ENABLED", raising=False)
    write_registry(config_dir)
    with SqliteQueueStore(tmp_path / "queue.db") as store:
        drain_id = store.record_drain_run(status="running", resource_status="none", started_at=NOW)
        job_id = store.create_job(
            target_mode="repo",
            repo_path="/repo",
            prompt="p",
            agent_harness="cmd",
            base_sha=SHA,
            image_digest=DIGEST,
            max_attempts=3,
            created_at=NOW,
            updated_at=NOW,
        )
        first = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert first is not None and first.job_id == job_id
        assert first.destination_ids_json == '["local-inference"]'
        store.complete_attempt(
            job_id, 1, target_status="retry_pending", retry_reason="empty_patch", now=ts(2)
        )
        assert store.get_job(job_id).data_policy == "local_only"

        second = store.claim_next_job(drain_id=drain_id, now=ts(3))
        assert second is not None and second.attempt_no == 2
        assert second.destination_ids_json == '["local-inference"]'
        assert second.data_policy == "local_only"
        store.complete_attempt(
            job_id, 2, target_status="retry_pending", retry_reason="empty_patch", now=ts(4)
        )
        write_registry(
            config_dir,
            {
                "local-inference": base_destinations()["local-inference"]
                | {"admin_verified_local": False}
            },
        )
        assert store.claim_next_job(drain_id=drain_id, now=ts(5)) is None
        job = store.get_job(job_id)
        assert job.status == "retry_pending"
        assert job.attempt_count == 2
        assert len(store.list_attempts(job_id)) == 2

    write_registry(config_dir, {"cloud-inference": destination_entry()})
    with SqliteQueueStore(tmp_path / "queue2.db") as store:
        registry = load_destination_registry(config_dir)
        drain_id = store.record_drain_run(status="running", resource_status="none", started_at=NOW)
        job_id = store.create_job(
            target_mode="repo",
            repo_path="/repo",
            prompt="p",
            agent_harness="cmd",
            base_sha=SHA,
            image_digest=DIGEST,
            data_policy="approved_endpoints",
            approved_destination_ids_json=["cloud-inference"],
            destination_policy_version=registry.approval_version,
            max_attempts=3,
            created_at=NOW,
            updated_at=NOW,
        )
        claimed = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert claimed is not None and claimed.job_id == job_id
        assert claimed.destination_ids_json == '["cloud-inference"]'
        store.complete_attempt(
            job_id, 1, target_status="retry_pending", retry_reason="empty_patch", now=ts(2)
        )
        write_registry(
            config_dir,
            {"cloud-inference": destination_entry(url="https://api2.example.com")},
        )
        assert store.claim_next_job(drain_id=drain_id, now=ts(3)) is None
        job = store.get_job(job_id)
        assert job.status == "retry_pending"
        assert job.attempt_count == 1
        assert job.destination_policy_version == registry.approval_version
        assert len(store.list_attempts(job_id)) == 1


# --- Dynamic destinations (Issue #107) ---------------------------------------

POD_ID = "abc123pod456"
POD_URL = f"https://{POD_ID}-8000.proxy.runpod.net"
PUBLIC_IP = "104.16.0.1"


def dynamic_entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "provider": "runpod",
        "kind": "inference",
        "locality": "cloud",
        "owner": "admin",
        "route": "provider",
        "admin_verified_local": False,
    }
    entry.update(overrides)
    return entry


def dynamic_registry(config_dir: Path) -> DestinationRegistry:
    write_registry(config_dir, base_destinations() | {"runpod-inference": dynamic_entry()})
    return load_destination_registry(config_dir)


def dynamic_destination(config_dir: Path) -> Destination:
    destination = dynamic_registry(config_dir).get("runpod-inference")
    assert destination is not None
    return destination


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the policy must not resolve or connect")

    monkeypatch.setattr("socket.getaddrinfo", refuse)
    monkeypatch.setattr("socket.create_connection", refuse)


def test_existing_digests_are_unchanged(config_dir: Path) -> None:
    """Fixed values computed before dynamic destinations were added."""
    write_registry(config_dir)
    registry = load_destination_registry(config_dir)
    assert registry.approval_version == (
        "1:3f38f227955173dc07654f2002fe2c0d2f454eb563374c5cb379ae673ee81b5d"
    )
    expected = {
        "local-inference": "bebf3712f66c72dd1d242d0587d359596d9e105106882d13f9e756df90905365",
        "local-kev": "7b08dd93ee5987dc7e0aae0ef0b6046de2427ddee665c17efbcd201560c8c8d2",
        "cloud-inference": "7bca9254ce1bc91621dab48576fd514ef6dab6a74a135cd0b562e3d46c0d0c16",
    }
    for destination_id, digest in expected.items():
        assert registry.destinations[destination_id].digest == digest

    # Adding a dynamic entry leaves the other entries' digests alone.
    extended = dynamic_registry(config_dir)
    for destination_id, digest in expected.items():
        assert extended.destinations[destination_id].digest == digest


def test_dynamic_destination_is_loaded_without_url(config_dir: Path) -> None:
    destination = dynamic_destination(config_dir)
    assert destination.provider == "runpod"
    assert destination.route == "provider"
    assert destination.url == ""
    assert destination.host == ""
    assert destination.normalized_definition() == dynamic_entry()
    # A fixed provider-route entry stays a fixed destination.
    fixed = load_destination_registry(config_dir).get("cloud-inference")
    assert fixed is not None and fixed.provider is None


@pytest.mark.parametrize(
    "entry",
    [
        dynamic_entry(url=POD_URL),
        dynamic_entry(allowed_ips=["104.16.0.0/12"]),
        dynamic_entry(tls_identity={"server_name": "x", "spki_sha256": "y"}),
        dynamic_entry(unknown=1),
        dynamic_entry(provider="other"),
        dynamic_entry(provider="RunPod"),
        dynamic_entry(provider=None),
        dynamic_entry(provider=["runpod"]),
        dynamic_entry(route="direct"),
        dynamic_entry(route="tunnel"),
        dynamic_entry(kind="kev"),
        dynamic_entry(kind="execution"),
        dynamic_entry(locality="local"),
        dynamic_entry(locality="private"),
        dynamic_entry(admin_verified_local=True),
        dynamic_entry(admin_verified_local=0),
        dynamic_entry(owner=" "),
        *(
            {key: value for key, value in dynamic_entry().items() if key != missing}
            for missing in dynamic_entry()
        ),
    ],
)
def test_dynamic_destination_format_errors(config_dir: Path, entry: dict[str, Any]) -> None:
    write_registry(config_dir, {"bad": entry})
    with pytest.raises(ConfigError):
        load_destination_registry(config_dir)


def test_local_only_never_allows_dynamic_destination(config_dir: Path) -> None:
    registry = dynamic_registry(config_dir)
    explicit = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=["runpod-inference"],
        destination_policy_version=registry.approval_version,
        registry=registry,
    )
    assert explicit.allowed is False
    implicit = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=registry,
    )
    assert implicit.destination_ids == ("local-inference",)
    for decision in (explicit, implicit):
        with pytest.raises(PolicyViolationError):
            authorize_dynamic_destination(decision, "runpod-inference", provider="runpod")

    write_registry(config_dir, {"runpod-inference": dynamic_entry()})
    only_dynamic = evaluate_job_policy(
        data_policy="local_only",
        approved_destination_ids=None,
        destination_policy_version=None,
        registry=load_destination_registry(config_dir),
    )
    assert only_dynamic.allowed is False

    # Even a hand-built decision that claims to allow it is refused.
    destination = registry.destinations["runpod-inference"]
    forged = DestinationPolicyDecision(
        allowed=True,
        data_policy="local_only",
        destination_ids=(destination.id,),
        destinations=(replace(destination, route="direct"),),
        policy_version=registry.approval_version,
    )
    with pytest.raises(PolicyViolationError, match="local_only"):
        authorize_dynamic_destination(forged, destination.id, provider="runpod")


def test_dynamic_destination_policy_and_approval_version(config_dir: Path) -> None:
    write_registry(config_dir)
    old_version = load_destination_registry(config_dir).approval_version
    registry = dynamic_registry(config_dir)
    assert registry.approval_version != old_version

    def evaluate(policy: str, ids: list[str] | None, version: str | None):
        return evaluate_job_policy(
            data_policy=policy,
            approved_destination_ids=ids,
            destination_policy_version=version,
            registry=registry,
        )

    ids = ["runpod-inference"]
    for allowed in (
        evaluate("approved_endpoints", ids, registry.approval_version),
        evaluate("cloud_allowed", ids, None),
        evaluate("cloud_allowed", None, registry.approval_version),
    ):
        destination = authorize_dynamic_destination(allowed, "runpod-inference", provider="runpod")
        assert destination.id == "runpod-inference"
        with pytest.raises(PolicyViolationError):
            authorize_dynamic_destination(allowed, "runpod-inference", provider="other")

    for denied in (
        evaluate("approved_endpoints", ids, None),
        evaluate("approved_endpoints", ids, old_version),
        evaluate("approved_endpoints", None, registry.approval_version),
        evaluate("approved_endpoints", ["cloud-inference"], registry.approval_version),
        evaluate("cloud_allowed", ids, old_version),
        evaluate("cloud_allowed", ["cloud-inference"], None),
    ):
        with pytest.raises(PolicyViolationError):
            authorize_dynamic_destination(denied, "runpod-inference", provider="runpod")

    # A fixed URL behind route: provider does not approve a launch.
    fixed = evaluate("cloud_allowed", ["cloud-inference"], None)
    with pytest.raises(PolicyViolationError):
        authorize_dynamic_destination(fixed, "cloud-inference", provider="runpod")


def check_dynamic(destination: Destination, **overrides: Any):
    arguments: dict[str, Any] = {
        "instance_id": POD_ID,
        "internal_port": 8000,
        "url": POD_URL,
        "port": 443,
        "resolved_addresses": [PUBLIC_IP],
    }
    return verify_dynamic_connection_target(destination, **(arguments | overrides))


def test_dynamic_connection_allows_only_the_launched_instance(
    config_dir: Path, no_network: None
) -> None:
    destination = dynamic_destination(config_dir)
    result = check_dynamic(
        destination, resolved_addresses=[PUBLIC_IP, "2606:4700::1", "2606:4700:0::1", PUBLIC_IP]
    )
    assert result.allowed is True
    assert result.reason is None
    assert result.target is not None
    assert result.target.url == f"{POD_URL}/v1"
    assert result.target.host == f"{POD_ID}-8000.proxy.runpod.net"
    assert result.target.port == 443
    assert result.target.allowed_ips == (PUBLIC_IP, "2606:4700::1")
    assert result.target.tls_identity is None

    other_port = check_dynamic(
        destination, internal_port=9000, url=f"https://{POD_ID}-9000.proxy.runpod.net"
    )
    assert other_port.allowed is True


@pytest.mark.parametrize(
    "url",
    [
        "https://other999pod-8000.proxy.runpod.net",
        f"https://{POD_ID}-8001.proxy.runpod.net",
        f"https://{POD_ID}.proxy.runpod.net",
        f"https://{POD_ID}-8000.proxy.runpod.net.evil.example",
        f"https://{POD_ID}-8000.proxy.runpod.net.",
        f"https://{POD_ID}-8000.proxy.runpod.com",
        f"https://{POD_ID}-8000.proxy-runpod.net",
        f"https://{POD_ID}-8000.evilproxy.runpod.net",
        f"https://x.{POD_ID}-8000.proxy.runpod.net",
        f"https://{POD_ID}-8000.x.proxy.runpod.net",
        f"http://{POD_ID}-8000.proxy.runpod.net",
        f"https://user:hunter2@{POD_ID}-8000.proxy.runpod.net",
        f"https://{POD_ID}-8000.proxy.runpod.net@evil.example",
        f"https://{POD_ID}-8000.proxy.runpod.net:8000",
        f"{POD_URL}/other",
        f"{POD_URL}?a=b",
        f"{POD_URL}\n",
        POD_URL.upper(),
        "",
        None,
    ],
)
def test_dynamic_connection_rejects_other_urls(
    config_dir: Path, no_network: None, url: Any
) -> None:
    result = check_dynamic(dynamic_destination(config_dir), url=url)
    assert result.allowed is False
    assert result.target is None
    assert "hunter2" not in (result.reason or "")


@pytest.mark.parametrize(
    "addresses",
    [
        ["10.0.0.1"],
        ["172.16.0.1"],
        ["192.168.1.1"],
        ["127.0.0.1"],
        ["169.254.169.254"],
        ["100.64.0.1"],
        ["0.0.0.0"],
        ["224.0.0.1"],
        ["240.0.0.1"],
        ["::1"],
        ["fe80::1"],
        ["fd00::1"],
        ["ff0e::1"],
        ["::ffff:10.0.0.1"],
        ["64:ff9b::a00:1"],
        ["2002:a00:1::1"],
        ["2606:4700::1%en0"],
        [PUBLIC_IP, "10.0.0.1"],
        ["not-an-ip"],
        [f"{PUBLIC_IP}/32"],
        [None],
        [],
        None,
        PUBLIC_IP,
    ],
)
def test_dynamic_connection_rejects_non_public_addresses(
    config_dir: Path, no_network: None, addresses: Any
) -> None:
    result = check_dynamic(dynamic_destination(config_dir), resolved_addresses=addresses)
    assert result.allowed is False
    assert result.target is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"port": 8000},
        {"port": 443.0},
        {"internal_port": 443},
        {"internal_port": 0, "url": f"https://{POD_ID}-0.proxy.runpod.net"},
        {"internal_port": 65536, "url": f"https://{POD_ID}-65536.proxy.runpod.net"},
        {"internal_port": True, "url": f"https://{POD_ID}-True.proxy.runpod.net"},
        {"internal_port": "8000"},
        *(
            {"instance_id": bad, "url": f"https://{bad}-8000.proxy.runpod.net"}
            for bad in ("", "evil.example/x", "a.b", "user@pod", "pod-1", "POD", "pod\n", "a" * 58)
        ),
        {"instance_id": None},
    ],
)
def test_dynamic_connection_rejects_bad_instance_or_port(
    config_dir: Path, no_network: None, overrides: dict[str, Any]
) -> None:
    assert check_dynamic(dynamic_destination(config_dir), **overrides).allowed is False


def test_fixed_and_dynamic_checks_do_not_mix(config_dir: Path, no_network: None) -> None:
    registry = dynamic_registry(config_dir)
    dynamic = registry.destinations["runpod-inference"]
    for url in (POD_URL, "", "https://api.example.com"):
        result = verify_connection_target(
            dynamic, url=url, port=443, resolved_addresses=[PUBLIC_IP]
        )
        assert result.allowed is False
        assert "dynamic destination" in (result.reason or "")
    with pytest.raises(PolicyViolationError):
        connection_target(dynamic)
    assert check_dynamic(registry.destinations["cloud-inference"]).allowed is False
