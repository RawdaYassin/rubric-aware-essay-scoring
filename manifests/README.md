# Manifests

No evaluation sample has been selected or frozen in T01. Sampling utilities and
integrity checks are implemented in `src/aes/data/sampling.py` and verified on
synthetic fixtures only.

- Private manifests (essay IDs, stratum, order, text hashes) must be written to
  `manifests/private/`, which is Git-ignored.
- Public artifacts may record only aggregate counts, schema version, seed/RNG
  description and manifest SHA-256 digests with no essay IDs.
- The held-out evaluation manifest remains unset until the final freeze
  amendment required by `docs/11_Final_Freeze_Checklist.md`.
