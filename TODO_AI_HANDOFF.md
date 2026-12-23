# Genesis Model — AI handoff TODO list (2026-12-23)

## Built/tested (45 local foundation tests)
- `communication_bridge.py` (12 tests): ATSM, MCP, A2A, FIPA-ACL, KQML, AgentSpeak, Gobble spec-gated, loopback bus.
- `identity.py` (5), `memory_layers.py` (4), `lowbit_codec.py` (5), `organism_sim.py` (4), `coordination.py` (4), `world_sim.py` (4), `platform_services.py` (7).
- CI green at `cc4b696` / latest.

## Next (highest priority)
- [ ] Production trained Genesis weights + CUDA runtime; current code is architecture/tests only.
- [ ] Native audio/speech/video runtime; vision tower real training; multimodal data pipeline extensions.
- [ ] BitNet/ternary real model integration + reproducible benchmark using original halving experiment data (historical 0.733 b/w claim remains unverified).
- [ ] Vector/hybrid GraphRAG retrieval (current `memory_layers` is lexical SQLite); embeddings integration with licence review.
- [ ] Connect bridge policy hooks to Agent-Bridge approvals; implement network transport adapters only after security review.
- [ ] Build remaining GMR feature backlog from audit; do not mark registry entries implemented without tests.
- [ ] Owner-supplied Gobble grammar required before implementing Gobble adapter conformance.
- [ ] Apply estate Decentralised Data Policy (`DECENTRALISED_DATA_POLICY.md`): all persistent app/project data on-chain or Nostr; private data encrypted; no central app DB.
- [ ] Apply estate Governance/Compliance policy (`GOVERNANCE_AND_COMPLIANCE.md`): restricted/standard/unrestricted + KYC/no-KYC modes, consensus gating and hard invariants; legal rule packs/KYC provider pending.
- [ ] Apply estate onboarding/Network ID policy (`ONBOARDING_AND_NETWORK_ID.md`): unique AI permit at username + OS ID + government-ID commitment -> Network ID required only for payments; browser/everyday not required; real KYC/provider, attestation and legal review pending.
