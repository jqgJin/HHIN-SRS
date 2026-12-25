"""Run the shared bridge invariants against this folder's NumPy 2 adapter."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "03_Hetionet_SRS_A"))
import test_bridge
import data

# unittest discovery runs this suite in its own interpreter with this folder first.
test_bridge.HERE = HERE
BridgeTests = test_bridge.BridgeTests


class AdapterTests(unittest.TestCase):
    def test_local_adapter(self):
        self.assertEqual(Path(data.__file__).resolve().parent, HERE)
        self.assertIs(test_bridge.prepare, data.prepare)
