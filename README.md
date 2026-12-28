# VZCT-Bench

Simulated variable-geometry cone-beam micro-CT instrument (`vzctsim`) for 3D solder/interconnect failure analysis:

- `vzctsim/physics.py` — polychromatic cone-beam forward model, beam hardening, scatter, focal spot, jitter, backlash, runout, and thermal drift.
- `vzctsim/phantom.py` — analytical PCB/BGA (`ClippedEllipsoid`, `SphereCut` fused pore clusters), Cu-pillar, PTH via, QFN, and MAR solder-block phantoms.
- `vzctsim/service.py` — local Unix/HTTP instrument daemon with append-only SHA256 ledger (`--gui-only` enforcement).
- `vzctsim/console_gui.py` — PySide6 interactive acquisition console.
- `vzctsim/recon.py`, `vzctsim/recon_cli.py` — FDK cone-beam reconstruction (NumPy / optional RTK backend).
- `deploy/osworld/runner/scripts/vm_prep/vzct/` — OSWorld-Science guest provisioning scripts.
