"""JEPA / world-model tooling for OpenRA-RL.

Submodules are intentionally lightweight:

- ``recording``: server-side trajectory recorder (numpy only)
- ``dataset``: transition/sequence dataset (numpy + torch)
- ``model``: small action-conditioned JEPA (torch)
- ``train``: training + linear-probe CLI (torch)
"""
