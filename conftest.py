"""Keep offline tests from probing real CAN interfaces."""

import os

os.environ.setdefault("LINKERBOT_CAN_IDENTITY", "0")
