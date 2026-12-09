#!/usr/bin/env python3
"""Export a PorTAL task as a standard PEFT adapter.

Edit the recipe block, then run:

    python examples/export_example.py

The published artifact contains the task latents, canonical core, and a base alignment; exporting
materializes one task as an ordinary PEFT LoRA adapter without loading the base language model.
"""

from __future__ import annotations

from pathlib import Path

from portallib import PortalModel

# ---------------------------------------------------------------------------
# Recipe: published PorTAL artifact -> task-specific PEFT adapter.
# ---------------------------------------------------------------------------

PORTAL_ARTIFACT = "RampPublic/portal-qwen3-4b"
PORTAL_ARTIFACT_REVISION: str | None = "v0.2.0"
TASK = "rte"
OUTPUT_DIR = Path("artifacts/portal-rte-qwen3-4b")

# ---------------------------------------------------------------------------
# End recipe.
# ---------------------------------------------------------------------------


def main() -> None:
    portal = PortalModel.from_pretrained(PORTAL_ARTIFACT, revision=PORTAL_ARTIFACT_REVISION)
    output = portal.export_peft(TASK, OUTPUT_DIR)
    print(f"Exported {TASK} adapter to {output}")


if __name__ == "__main__":
    main()
