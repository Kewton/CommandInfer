"""Destination data policy and the administrator destination registry."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from commandinfer.config import ConfigError, get_user_config_dir
from commandinfer.jobqueue.store import PolicyViolationError
from commandinfer.package_proxy import REGISTRY_LIST_VERSION
from commandinfer.providers.base import ProviderConfigError
from commandinfer.providers.endpoint import validate_endpoint_url

DATA_POLICIES = ("local_only", "approved_endpoints", "cloud_allowed")
DESTINATION_KINDS = ("inference", "kev", "execution", "delivery")
LOCALITIES = ("local", "private", "cloud")
ROUTES = ("direct", "proxy", "tunnel", "provider")
POLICY_ROUTES: dict[str, frozenset[str]] = {
    "local_only": frozenset({"direct", "proxy"}),
    "approved_endpoints": frozenset(ROUTES),
    "cloud_allowed": frozenset(ROUTES),
}
DESTINATIONS_FILENAME = "destinations.yaml"
DYNAMIC_PROVIDERS = ("runpod",)
DYNAMIC_DESTINATION_PORT = 443

# What the agent of a Harbor job may reach besides the inference proxy (Issue #147).  The
# harness option ``harbor.agent_network`` and the tag say the same.
AGENT_NETWORK_OPTION = "agent_network"
AGENT_NETWORK_TAG = "terminal-bench:agent-network="
PACKAGE_REGISTRIES = "package-registries"

_REQUIRED_DESTINATION_KEYS = frozenset(
    {"url", "kind", "locality", "owner", "route", "admin_verified_local"}
)
_OPTIONAL_DESTINATION_KEYS = frozenset({"allowed_ips", "tls_identity"})
# A dynamic destination has no URL until its instance starts, so nothing that
# describes a fixed peer (url, allowed_ips, tls_identity) may be written for it.
_DYNAMIC_DESTINATION_KEYS = frozenset(
    {"provider", "kind", "locality", "owner", "route", "admin_verified_local"}
)
# Lowercase letters and digits only: the id becomes part of a single DNS label
# (63 characters at most, including "-<port>") and must not add another one.
_RUNPOD_INSTANCE_ID_PATTERN = re.compile(r"[a-z0-9]{1,57}")
_IPV6_GLOBAL_UNICAST = ipaddress.ip_network("2000::/3")
_ALLOWED_TOP_KEYS = frozenset({"version", "destinations"})


@dataclass(frozen=True)
class TLSIdentity:
    """TLS identity expected for a destination."""

    server_name: str
    spki_sha256: str


@dataclass(frozen=True)
class Destination:
    """One approved destination from ``destinations.yaml``.

    ``provider`` is set only for a dynamic destination, whose URL is known after
    its instance starts: ``url`` and ``host`` are then empty, and only
    :func:`verify_dynamic_connection_target` can allow a connection.
    """

    id: str
    url: str
    scheme: str
    host: str
    port: int
    kind: str
    locality: str
    owner: str
    route: str
    admin_verified_local: bool
    allowed_ips: tuple[str, ...] = ()
    tls_identity: TLSIdentity | None = None
    provider: str | None = None

    def normalized_definition(self) -> dict[str, Any]:
        if self.provider is not None:
            return {
                "provider": self.provider,
                "kind": self.kind,
                "locality": self.locality,
                "owner": self.owner,
                "route": self.route,
                "admin_verified_local": self.admin_verified_local,
            }
        definition: dict[str, Any] = {
            "url": self.url,
            "kind": self.kind,
            "locality": self.locality,
            "owner": self.owner,
            "route": self.route,
            "admin_verified_local": self.admin_verified_local,
        }
        if self.allowed_ips:
            definition["allowed_ips"] = list(self.allowed_ips)
        if self.tls_identity is not None:
            definition["tls_identity"] = {
                "server_name": self.tls_identity.server_name,
                "spki_sha256": self.tls_identity.spki_sha256,
            }
        return definition

    @property
    def digest(self) -> str:
        payload = {"id": self.id, **self.normalized_definition()}
        return _sha256_text(_canonical_json(payload))


@dataclass(frozen=True)
class DestinationRegistry:
    """Validated destination registry bound to a version and content digest."""

    version: int
    destinations: Mapping[str, Destination]
    digest: str
    path: Path | None = None

    @property
    def approval_version(self) -> str:
        return f"{self.version}:{self.digest}"

    def get(self, destination_id: str) -> Destination | None:
        return self.destinations.get(destination_id)


@dataclass(frozen=True)
class DestinationPolicyDecision:
    """Result of evaluating a job's destination policy."""

    allowed: bool
    data_policy: str
    destination_ids: tuple[str, ...]
    destinations: tuple[Destination, ...]
    policy_version: str | None
    reason: str | None = None

    def ensure_allowed(self) -> None:
        if not self.allowed:
            raise PolicyViolationError(self.reason or "destination policy denied the request")


@dataclass(frozen=True)
class ConnectionTarget:
    """Host, port, pinned addresses and TLS identity needed for runtime matching."""

    destination_id: str
    url: str
    scheme: str
    host: str
    port: int
    route: str
    locality: str
    allowed_ips: tuple[str, ...]
    tls_identity: TLSIdentity | None


@dataclass(frozen=True)
class ConnectionCheckResult:
    """Result of checking an actual connection target against a destination.

    ``target`` is set only when a dynamic destination is allowed; its
    ``allowed_ips`` are the verified addresses the connection must be pinned to.
    """

    allowed: bool
    destination_id: str
    reason: str | None = None
    target: ConnectionTarget | None = None


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _non_blank_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a non-empty string")
    return value.strip()


def _parse_allowed_ips(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{label} must be a non-empty list of IP addresses or CIDRs")
    normalized: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{label} contains an invalid IP address or CIDR")
        try:
            network = ipaddress.ip_network(item.strip(), strict=False)
        except ValueError:
            raise ConfigError(f"{label} contains an invalid IP address or CIDR: {item!r}") from None
        normalized.add(str(network))
    return tuple(sorted(normalized))


def _parse_tls_identity(value: Any, label: str) -> TLSIdentity:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be a mapping")
    unknown = set(value) - {"server_name", "spki_sha256"}
    if unknown:
        raise ConfigError(f"{label} has unknown keys: {sorted(unknown)}")
    if "server_name" not in value or "spki_sha256" not in value:
        raise ConfigError(f"{label} requires server_name and spki_sha256")
    server_name = _non_blank_string(value["server_name"], f"{label}.server_name").lower()
    spki_sha256 = _non_blank_string(value["spki_sha256"], f"{label}.spki_sha256")
    return TLSIdentity(server_name=server_name, spki_sha256=spki_sha256)


def _parse_dynamic_destination(
    destination_id: str, data: Mapping[Any, Any], label: str
) -> Destination:
    keys = set(data)
    unknown = keys - _DYNAMIC_DESTINATION_KEYS
    if unknown:
        raise ConfigError(
            f"{label} has keys not allowed with provider: {sorted(str(key) for key in unknown)}"
        )
    missing = _DYNAMIC_DESTINATION_KEYS - keys
    if missing:
        raise ConfigError(f"{label} is missing keys: {sorted(missing)}")
    provider = data["provider"]
    if provider not in DYNAMIC_PROVIDERS:
        raise ConfigError(f"{label}.provider must be one of {DYNAMIC_PROVIDERS}")
    if data["route"] != "provider":
        raise ConfigError(f"{label}.route must be 'provider' when provider is set")
    if data["kind"] != "inference":
        raise ConfigError(f"{label}.kind must be 'inference' when provider is set")
    if data["locality"] != "cloud":
        raise ConfigError(f"{label}.locality must be 'cloud' when provider is set")
    if data["admin_verified_local"] is not False:
        raise ConfigError(f"{label}.admin_verified_local must be false when provider is set")
    return Destination(
        id=destination_id,
        url="",
        scheme="https",
        host="",
        port=DYNAMIC_DESTINATION_PORT,
        kind="inference",
        locality="cloud",
        owner=_non_blank_string(data["owner"], f"{label}.owner"),
        route="provider",
        admin_verified_local=False,
        provider=provider,
    )


def _parse_destination(destination_id: str, data: Any, label: str) -> Destination:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{label} must be a mapping")
    if "provider" in data:
        return _parse_dynamic_destination(destination_id, data, label)
    keys = set(data)
    unknown = keys - _REQUIRED_DESTINATION_KEYS - _OPTIONAL_DESTINATION_KEYS
    if unknown:
        raise ConfigError(f"{label} has unknown keys: {sorted(unknown)}")
    missing = _REQUIRED_DESTINATION_KEYS - keys
    if missing:
        raise ConfigError(f"{label} is missing keys: {sorted(missing)}")

    kind = data["kind"]
    if kind not in DESTINATION_KINDS:
        raise ConfigError(f"{label}.kind must be one of {DESTINATION_KINDS}")
    locality = data["locality"]
    if locality not in LOCALITIES:
        raise ConfigError(f"{label}.locality must be one of {LOCALITIES}")
    route = data["route"]
    if route not in ROUTES:
        raise ConfigError(f"{label}.route must be one of {ROUTES}")
    owner = _non_blank_string(data["owner"], f"{label}.owner")
    admin_verified_local = data["admin_verified_local"]
    if not isinstance(admin_verified_local, bool):
        raise ConfigError(f"{label}.admin_verified_local must be a boolean")
    raw_url = _non_blank_string(data["url"], f"{label}.url")
    try:
        endpoint = validate_endpoint_url(raw_url)
    except (ProviderConfigError, ValueError) as exc:
        raise ConfigError(f"{label}.url is invalid: {exc}") from None
    allowed_ips: tuple[str, ...] = ()
    if "allowed_ips" in data:
        allowed_ips = _parse_allowed_ips(data["allowed_ips"], f"{label}.allowed_ips")
    tls_identity: TLSIdentity | None = None
    if "tls_identity" in data:
        tls_identity = _parse_tls_identity(data["tls_identity"], f"{label}.tls_identity")
    return Destination(
        id=destination_id,
        url=endpoint.base_url,
        scheme=endpoint.scheme,
        host=endpoint.host,
        port=endpoint.port,
        kind=kind,
        locality=locality,
        owner=owner,
        route=route,
        admin_verified_local=admin_verified_local,
        allowed_ips=allowed_ips,
        tls_identity=tls_identity,
    )


def _registry_digest(destinations: Mapping[str, Destination]) -> str:
    payload = {
        destination_id: destination.normalized_definition()
        for destination_id, destination in sorted(destinations.items())
    }
    return _sha256_text(_canonical_json(payload))


def load_destination_registry(config_dir: Path | None = None) -> DestinationRegistry:
    """Load and validate ``destinations.yaml`` from the configuration directory."""
    base = Path(config_dir).expanduser() if config_dir is not None else get_user_config_dir()
    path = base / DESTINATIONS_FILENAME
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        empty: dict[str, Destination] = {}
        return DestinationRegistry(version=0, destinations=empty, digest=_registry_digest(empty))
    except OSError as exc:
        raise ConfigError(f"{path.name}: cannot inspect file: {exc.strerror}") from None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ConfigError(f"{path.name} must be a regular file, not a symbolic link")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path.name}: cannot read file: {exc}") from None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: YAML syntax error: {exc}") from None
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path.name}: must be a YAML mapping")
    unknown = set(raw) - _ALLOWED_TOP_KEYS
    if unknown:
        raise ConfigError(f"{path.name}: unknown keys: {sorted(unknown)}")
    if "version" not in raw:
        raise ConfigError(f"{path.name}: version is required")
    version = raw["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
        raise ConfigError(f"{path.name}: version must be a positive integer")
    raw_destinations = raw.get("destinations")
    if raw_destinations is None:
        raw_destinations = {}
    if not isinstance(raw_destinations, Mapping):
        raise ConfigError(f"{path.name}: destinations must be a mapping")
    destinations: dict[str, Destination] = {}
    for raw_id, entry in raw_destinations.items():
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ConfigError(f"{path.name}: destination ids must be non-empty strings")
        destination_id = raw_id.strip()
        if destination_id != raw_id:
            raise ConfigError(f"{path.name}: destination id {raw_id!r} has surrounding whitespace")
        destinations[destination_id] = _parse_destination(
            destination_id, entry, f"{path.name}: destinations.{destination_id}"
        )
    return DestinationRegistry(
        version=version,
        destinations=destinations,
        digest=_registry_digest(destinations),
        path=path,
    )


def _parse_approved_ids(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return ()
    if isinstance(raw, str):
        if not raw.strip():
            return ()
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return None
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parsed = list(raw)
    else:
        return None
    if not isinstance(parsed, list):
        return None
    ids: list[str] = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            return None
        ids.append(item)
    if len(set(ids)) != len(ids):
        return None
    return tuple(ids)


def _deny(
    data_policy: str, registry: DestinationRegistry, reason: str
) -> DestinationPolicyDecision:
    return DestinationPolicyDecision(
        allowed=False,
        data_policy=data_policy,
        destination_ids=(),
        destinations=(),
        policy_version=registry.approval_version,
        reason=reason,
    )


def evaluate_job_policy(
    *,
    data_policy: str,
    approved_destination_ids: Sequence[str] | str | None,
    destination_policy_version: str | None,
    registry: DestinationRegistry,
    kev_enabled: bool = False,
    required_kinds: Sequence[str] | None = None,
) -> DestinationPolicyDecision:
    """Evaluate the destination policy for one job against the registry."""
    if data_policy not in DATA_POLICIES:
        return _deny(data_policy, registry, f"unknown data_policy {data_policy!r}")
    if not isinstance(kev_enabled, bool):
        return _deny(data_policy, registry, "kev_enabled must be a boolean")
    requested_kinds: tuple[str, ...]
    if required_kinds is None:
        requested_kinds = ("inference",)
    else:
        requested_kinds = tuple(required_kinds)
        if not requested_kinds:
            return _deny(data_policy, registry, "required_kinds must not be empty")
    for kind in requested_kinds:
        if kind not in DESTINATION_KINDS:
            return _deny(data_policy, registry, f"unsupported destination kind {kind!r}")
    kinds = tuple(dict.fromkeys(requested_kinds + (("kev",) if kev_enabled else ())))
    if "kev" in kinds and not kev_enabled:
        return _deny(data_policy, registry, "kev destination requires KEV_ENABLED")
    approved = _parse_approved_ids(approved_destination_ids)
    if approved is None:
        return _deny(data_policy, registry, "malformed approved_destination_ids_json")
    if destination_policy_version is not None:
        if (
            not isinstance(destination_policy_version, str)
            or not destination_policy_version.strip()
        ):
            return _deny(data_policy, registry, "destination_policy_version must be non-blank")
        if destination_policy_version != registry.approval_version:
            return _deny(
                data_policy,
                registry,
                "destination registry changed; re-approval is required",
            )

    allowed_routes = POLICY_ROUTES[data_policy]
    if data_policy == "local_only":
        candidates: list[Destination] = []
        if approved:
            for destination_id in approved:
                destination = registry.get(destination_id)
                if destination is None:
                    return _deny(
                        data_policy, registry, f"destination {destination_id!r} is unknown"
                    )
                if not (destination.locality == "local" and destination.admin_verified_local):
                    return _deny(
                        data_policy,
                        registry,
                        f"destination {destination_id!r} is not admin-verified local",
                    )
                if destination.route not in allowed_routes:
                    return _deny(
                        data_policy,
                        registry,
                        f"destination {destination_id!r} route {destination.route!r} is not"
                        " supported for local_only",
                    )
                candidates.append(destination)
        else:
            for destination_id in sorted(registry.destinations):
                destination = registry.destinations[destination_id]
                if destination.locality != "local" or not destination.admin_verified_local:
                    continue
                if destination.route not in allowed_routes:
                    continue
                candidates.append(destination)
    elif data_policy == "approved_endpoints":
        if not approved:
            return _deny(
                data_policy, registry, "approved_endpoints requires approved_destination_ids"
            )
        if destination_policy_version is None:
            return _deny(
                data_policy,
                registry,
                "approved_endpoints requires destination_policy_version agreement",
            )
        candidates = []
        for destination_id in approved:
            destination = registry.get(destination_id)
            if destination is None:
                return _deny(data_policy, registry, f"destination {destination_id!r} is unknown")
            if destination.route not in allowed_routes:
                return _deny(
                    data_policy,
                    registry,
                    f"destination {destination_id!r} route {destination.route!r} is not supported",
                )
            candidates.append(destination)
    else:
        if approved:
            candidate_ids = approved
        else:
            candidate_ids = tuple(sorted(registry.destinations))
        candidates = []
        for destination_id in candidate_ids:
            destination = registry.get(destination_id)
            if destination is None:
                return _deny(data_policy, registry, f"destination {destination_id!r} is unknown")
            if destination.route not in allowed_routes:
                return _deny(
                    data_policy,
                    registry,
                    f"destination {destination_id!r} route {destination.route!r} is not supported",
                )
            candidates.append(destination)

    eligible: list[Destination] = []
    for destination in candidates:
        if destination.kind not in kinds:
            continue
        if destination.kind == "kev" and not kev_enabled:
            continue
        eligible.append(destination)
    for kind in kinds:
        if not any(destination.kind == kind for destination in eligible):
            return _deny(
                data_policy,
                registry,
                f"no allowed {kind} destination satisfies data_policy {data_policy}",
            )
    eligible.sort(key=lambda destination: destination.id)
    return DestinationPolicyDecision(
        allowed=True,
        data_policy=data_policy,
        destination_ids=tuple(destination.id for destination in eligible),
        destinations=tuple(eligible),
        policy_version=registry.approval_version,
    )


def filter_allowed_destinations(
    decision: DestinationPolicyDecision, *, kind: str, kev_enabled: bool = False
) -> tuple[Destination, ...]:
    """Return the allowed destinations for one kind (empty when denied)."""
    if not decision.allowed or kind not in DESTINATION_KINDS:
        return ()
    if kind == "kev" and not kev_enabled:
        return ()
    allowed_routes = POLICY_ROUTES.get(decision.data_policy, frozenset())
    return tuple(
        destination
        for destination in decision.destinations
        if destination.kind == kind and destination.route in allowed_routes
    )


def authorize_destination(
    decision: DestinationPolicyDecision,
    destination_id: str,
    *,
    kind: str,
    kev_enabled: bool = False,
) -> Destination:
    """Return one allowed destination or raise :class:`PolicyViolationError`."""
    decision.ensure_allowed()
    if kind not in DESTINATION_KINDS:
        raise PolicyViolationError(f"unsupported destination kind {kind!r}")
    if kind == "kev" and not kev_enabled:
        raise PolicyViolationError("kev destination requires KEV_ENABLED")
    destination = next((item for item in decision.destinations if item.id == destination_id), None)
    if destination is None or destination_id not in decision.destination_ids:
        raise PolicyViolationError(f"destination {destination_id!r} is not allowed")
    if destination.kind != kind:
        raise PolicyViolationError(
            f"destination {destination_id!r} has kind {destination.kind!r}, not {kind!r}"
        )
    if destination.route not in POLICY_ROUTES.get(decision.data_policy, frozenset()):
        raise PolicyViolationError(
            f"destination {destination_id!r} route {destination.route!r} is not supported"
        )
    return destination


def authorize_dynamic_destination(
    decision: DestinationPolicyDecision, destination_id: str, *, provider: str
) -> Destination:
    """Before launch: return the dynamic destination the job may use, or raise.

    This starts nothing. After the instance starts, the actual URL must still
    pass :func:`verify_dynamic_connection_target`.
    """
    destination = authorize_destination(decision, destination_id, kind="inference")
    if decision.data_policy == "local_only":
        raise PolicyViolationError("local_only never allows a dynamic destination")
    if destination.provider is None or destination.provider != provider:
        raise PolicyViolationError(
            f"destination {destination_id!r} is not a dynamic {provider!r} destination"
        )
    return destination


def connection_target(destination: Destination) -> ConnectionTarget:
    """Return the host, port, allowed addresses and TLS identity to verify."""
    if destination.provider is not None:
        raise PolicyViolationError(
            f"destination {destination.id!r} is dynamic and has no target before launch"
        )
    return ConnectionTarget(
        destination_id=destination.id,
        url=destination.url,
        scheme=destination.scheme,
        host=destination.host,
        port=destination.port,
        route=destination.route,
        locality=destination.locality,
        allowed_ips=destination.allowed_ips,
        tls_identity=destination.tls_identity,
    )


def _default_resolver(host: str) -> Sequence[str]:
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if isinstance(sockaddr, tuple) and sockaddr:
            addresses.append(str(sockaddr[0]))
    return addresses


def _is_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if address.is_multicast or not address.is_global:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        # Outside 2000::/3 an address can embed a private IPv4 one (NAT64,
        # IPv4-mapped); 6to4 and Teredo do so inside it.
        return (
            address in _IPV6_GLOBAL_UNICAST
            and address.scope_id is None
            and address.sixtofour is None
            and address.teredo is None
        )
    return True


def verify_dynamic_connection_target(
    destination: Destination,
    *,
    instance_id: str,
    internal_port: int,
    url: str,
    port: int,
    resolved_addresses: Sequence[str],
) -> ConnectionCheckResult:
    """After launch: verify the actual URL of the instance this run started.

    ``internal_port`` is the port inside the instance, which is part of the host
    name; ``port`` is the port to connect to, always 443. This resolves and
    connects to nothing. When allowed, the caller connects to
    ``result.target.url`` with the usual CA and host name verification, and only
    to the addresses in ``result.target.allowed_ips``.
    """

    def deny(reason: str) -> ConnectionCheckResult:
        return ConnectionCheckResult(False, destination.id, reason)

    if (
        destination.provider != "runpod"
        or destination.route != "provider"
        or destination.kind != "inference"
        or destination.locality != "cloud"
    ):
        return deny("destination is not a dynamic runpod destination")
    if not isinstance(instance_id, str) or not _RUNPOD_INSTANCE_ID_PATTERN.fullmatch(instance_id):
        return deny("invalid instance_id")
    if type(internal_port) is not int or not 1 <= internal_port <= 65535:
        return deny("invalid internal_port")
    if type(port) is not int or port != DYNAMIC_DESTINATION_PORT:
        return deny(f"connection port must be {DYNAMIC_DESTINATION_PORT}")
    host = f"{instance_id}-{internal_port}.proxy.runpod.net"
    # Compare the raw string, not a parsed URL, so no normalization can make a
    # different URL look equal. The actual URL may hold credentials: never echo it.
    if url != f"https://{host}":
        return deny(f"URL does not match https://{host}")

    if isinstance(resolved_addresses, str) or not resolved_addresses:
        return deny("no resolved addresses")
    pinned: list[str] = []
    for raw in resolved_addresses:
        if not isinstance(raw, str):
            return deny("invalid resolved address")
        try:
            address = ipaddress.ip_address(raw)
        except ValueError:
            return deny(f"invalid resolved address {raw!r}")
        if not _is_public_address(address):
            return deny(f"resolved address {address} is not public")
        if str(address) not in pinned:
            pinned.append(str(address))
    return ConnectionCheckResult(
        True,
        destination.id,
        target=ConnectionTarget(
            destination_id=destination.id,
            url=f"https://{host}/v1",
            scheme="https",
            host=host,
            port=DYNAMIC_DESTINATION_PORT,
            route=destination.route,
            locality=destination.locality,
            allowed_ips=tuple(pinned),
            tls_identity=None,
        ),
    )


def verify_connection_target(
    destination: Destination,
    *,
    url: str,
    port: int,
    resolved_addresses: Sequence[str] | None = None,
    resolver: Callable[[str], Sequence[str]] | None = None,
    tls_server_name: str | None = None,
    tls_spki_sha256: str | None = None,
    kev_enabled: bool = False,
) -> ConnectionCheckResult:
    """Verify the actual connection target (URL, port, addresses, TLS identity)."""
    if destination.provider is not None:
        return ConnectionCheckResult(
            False, destination.id, "dynamic destination needs the launched instance to be verified"
        )
    if destination.kind == "kev" and not kev_enabled:
        return ConnectionCheckResult(False, destination.id, "kev destination requires KEV_ENABLED")
    try:
        actual = validate_endpoint_url(url)
    except (ProviderConfigError, ValueError) as exc:
        return ConnectionCheckResult(False, destination.id, f"invalid URL: {exc}")
    if port != destination.port:
        return ConnectionCheckResult(
            False, destination.id, f"port {port} does not match destination port {destination.port}"
        )
    if actual.base_url != destination.url:
        return ConnectionCheckResult(
            False, destination.id, f"URL {actual.base_url} does not match {destination.url}"
        )
    if actual.port != destination.port or actual.host != destination.host:
        return ConnectionCheckResult(False, destination.id, "host or port does not match")

    if resolved_addresses is None:
        if resolver is None:
            resolver = _default_resolver
        try:
            resolved_addresses = resolver(destination.host)
        except Exception as exc:
            return ConnectionCheckResult(False, destination.id, f"name resolution failed: {exc}")
    if not resolved_addresses:
        return ConnectionCheckResult(False, destination.id, "no resolved addresses")
    parsed_addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for raw in resolved_addresses:
        if not isinstance(raw, str) or not raw.strip():
            return ConnectionCheckResult(False, destination.id, "invalid resolved address")
        try:
            parsed_addresses.append(ipaddress.ip_address(raw.strip()))
        except ValueError:
            return ConnectionCheckResult(False, destination.id, f"invalid resolved address {raw!r}")
    if destination.allowed_ips:
        networks = [ipaddress.ip_network(item, strict=False) for item in destination.allowed_ips]
        for address in parsed_addresses:
            if not any(
                address.version == network.version and address in network for network in networks
            ):
                return ConnectionCheckResult(
                    False,
                    destination.id,
                    f"resolved address {address} is not inside allowed_ips",
                )
    if destination.tls_identity is not None:
        expected = destination.tls_identity
        if (
            not isinstance(tls_server_name, str)
            or tls_server_name.strip().lower() != expected.server_name.lower()
        ):
            return ConnectionCheckResult(False, destination.id, "TLS server_name does not match")
        if not isinstance(tls_spki_sha256, str) or tls_spki_sha256.strip() != expected.spki_sha256:
            return ConnectionCheckResult(False, destination.id, "TLS spki_sha256 does not match")
    return ConnectionCheckResult(True, destination.id, None)


def resolve_import_policy(input_policy: str | None = None, *, cli_policy: str | None = None) -> str:
    """Resolve the data policy for a task import; input cannot widen local_only."""
    if cli_policy is not None and cli_policy not in DATA_POLICIES:
        raise ValueError(f"cli_policy must be one of {DATA_POLICIES}")
    if input_policy is not None:
        if not isinstance(input_policy, str):
            raise PolicyViolationError("input data_policy must be a string")
        if input_policy.strip() != "local_only":
            raise PolicyViolationError(
                f"input line cannot widen data_policy to {input_policy!r}; only an explicit CLI"
                " policy flag may widen it"
            )
    if cli_policy is not None:
        return cli_policy
    return "local_only"


def _loaded(raw: Any, kind: type, label: str) -> Any:
    """Return a JSON column as ``kind``; an empty one when it is not set."""
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            raise PolicyViolationError(f"{label} is not valid JSON") from None
    if raw is None or raw == "":
        return kind()
    if not isinstance(raw, kind) and not (kind is list and isinstance(raw, tuple)):
        raise PolicyViolationError(f"{label} has the wrong type")
    return raw


def package_registries_setting() -> dict[str, Any]:
    """Return the value of ``harbor.agent_network`` for the current list of registries."""
    return {"policy": PACKAGE_REGISTRIES, "list_version": REGISTRY_LIST_VERSION}


def package_registries_tag() -> str:
    return f"{AGENT_NETWORK_TAG}{PACKAGE_REGISTRIES}@{REGISTRY_LIST_VERSION}"


def check_agent_network(
    *, target_mode: Any, data_policy: Any, harness_options: Any, tags: Any
) -> bool:
    """Return whether the job lets its agent reach the package registries.

    Raise :class:`PolicyViolationError` when it asks for that in any way that is not exactly
    the supported one.  Every entry of the queue and every runner calls this.
    """
    options = _loaded(harness_options, dict, "harness_options")
    harbor = options.get("harbor")
    chosen = isinstance(harbor, Mapping) and AGENT_NETWORK_OPTION in harbor
    found = [
        tag
        for tag in _loaded(tags, list, "tags")
        if isinstance(tag, str) and tag.strip().startswith(AGENT_NETWORK_TAG)
    ]
    if not chosen and not found:
        return False
    name = f"harbor.{AGENT_NETWORK_OPTION}"
    if target_mode != "container":
        raise PolicyViolationError(f"{name} is supported only for container jobs")
    setting = harbor[AGENT_NETWORK_OPTION] if chosen else None
    wanted = package_registries_setting()
    # A comparison alone would take true and 1.0 for the version 1.
    exact = setting == wanted and type(setting["list_version"]) is int
    if chosen and not exact:
        raise PolicyViolationError(f"{name} must be {json.dumps(wanted)}")
    if not chosen or found != [package_registries_tag()]:
        raise PolicyViolationError(
            f"{name} and exactly one tag {package_registries_tag()!r} must be given together"
        )
    if data_policy != "cloud_allowed":
        raise PolicyViolationError(f"{name} requires data_policy 'cloud_allowed'")
    extra = options.get("extra_args")
    for value in extra if isinstance(extra, (list, tuple)) else (extra,):
        if isinstance(value, str) and value.strip().partition("=")[0] == "--offline":
            raise PolicyViolationError(f"{name} and the agent argument --offline contradict")
    return True


def check_job_agent_network(job: Any) -> bool:
    """:func:`check_agent_network` for a job row."""
    return check_agent_network(
        target_mode=getattr(job, "target_mode", None),
        data_policy=getattr(job, "data_policy", None),
        harness_options=getattr(job, "harness_options_json", None),
        tags=getattr(job, "tags_json", None),
    )


def kev_enabled_from_env(env: Mapping[str, str] | None = None) -> bool:
    """Read ``KEV_ENABLED`` with the same truthiness as the batch runner."""
    source = os.environ if env is None else env
    raw = source.get("KEV_ENABLED")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


__all__ = [
    "AGENT_NETWORK_OPTION",
    "AGENT_NETWORK_TAG",
    "PACKAGE_REGISTRIES",
    "DATA_POLICIES",
    "DESTINATION_KINDS",
    "DESTINATIONS_FILENAME",
    "DYNAMIC_DESTINATION_PORT",
    "DYNAMIC_PROVIDERS",
    "LOCALITIES",
    "POLICY_ROUTES",
    "ROUTES",
    "ConnectionCheckResult",
    "ConnectionTarget",
    "Destination",
    "DestinationPolicyDecision",
    "DestinationRegistry",
    "TLSIdentity",
    "authorize_destination",
    "authorize_dynamic_destination",
    "connection_target",
    "evaluate_job_policy",
    "filter_allowed_destinations",
    "kev_enabled_from_env",
    "load_destination_registry",
    "resolve_import_policy",
    "verify_connection_target",
    "verify_dynamic_connection_target",
]
