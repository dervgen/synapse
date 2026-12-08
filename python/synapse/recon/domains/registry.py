"""Registry and router for multi-domain 3D reconstruction DomainPacks."""

from __future__ import annotations

from synapse.errors import ContractValidationError
from synapse.recon.domains.base import AssetDomain, DomainPack

_DOMAIN_PACK_REGISTRY: dict[str, DomainPack] = {}


def register_domain_pack(pack: DomainPack) -> None:
    """Register a ``DomainPack`` implementation under its ``domain_id``."""
    key = str(pack.domain_id).strip().lower()
    if not key:
        raise ContractValidationError(
            "DomainPack.domain_id must be a non-empty string.",
            agent_fix_hint="Set a valid domain_id (e.g. 'footwear', 'apparel', 'jewelry', 'hair_groom').",
        )
    _DOMAIN_PACK_REGISTRY[key] = pack


def get_domain_pack(domain: AssetDomain | str) -> DomainPack:
    """Resolve a registered ``DomainPack`` by domain name (fail-closed exit 10 if unknown)."""
    key = str(domain).strip().lower()
    if key not in _DOMAIN_PACK_REGISTRY:
        available = ", ".join(sorted(_DOMAIN_PACK_REGISTRY.keys()))
        raise ContractValidationError(
            f"Unknown reconstruction domain '{domain}'. Registered domains: [{available}]",
            agent_fix_hint=f"Use one of the registered domains: {available}.",
        )
    return _DOMAIN_PACK_REGISTRY[key]


def list_domain_packs() -> list[dict[str, object]]:
    """Return metadata summaries of all registered domain packs."""
    out: list[dict[str, object]] = []
    for key in sorted(_DOMAIN_PACK_REGISTRY.keys()):
        pack = _DOMAIN_PACK_REGISTRY[key]
        out.append(
            {
                "domain_id": pack.domain_id,
                "supported_representations": list(pack.supported_representations),
                "default_topology_policy": pack.default_topology_policy,
                "default_shading_mode": pack.default_shading_mode,
            }
        )
    return out
