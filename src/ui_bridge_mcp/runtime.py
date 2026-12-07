"""Process-wide mutable state shared by the tool handlers.

Handlers read these as ``runtime.<name>`` at call time and never import the
names, so a test that patches ``runtime.<name>`` is seen by every reader.
"""

from __future__ import annotations

from .agent_view import DiffTracker, RefManager
from .client import UIBridgeClient
from .screenshot import BaselineStore, DeltaEncoder

client: UIBridgeClient | None = None
baseline_store = BaselineStore()
delta_encoder = DeltaEncoder()
ref_manager = RefManager()
control_diff_tracker = DiffTracker()
sdk_diff_tracker = DiffTracker()


def get_client() -> UIBridgeClient:
    """Get or create the UI Bridge client."""
    global client
    if client is None:
        client = UIBridgeClient()
    return client
