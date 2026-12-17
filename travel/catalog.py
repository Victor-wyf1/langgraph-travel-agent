"""Ontology-backed catalog projections for backward-compatible imports."""

from __future__ import annotations

from .ontology import DEFAULT_ONTOLOGY, ZONE

KINDS = DEFAULT_ONTOLOGY.domain_ids()
LABELS = DEFAULT_ONTOLOGY.labels_map()
PROVIDERS = DEFAULT_ONTOLOGY.providers_map()
PROVIDER_TO_KIND = {v: k for k, v in PROVIDERS.items()}
TERMS = DEFAULT_ONTOLOGY.terms_map()
