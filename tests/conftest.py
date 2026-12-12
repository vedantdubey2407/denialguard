import os
import tempfile

# Keep the test audit trail out of artifacts/audit.db.
os.environ["DENIALGUARD_DB"] = os.path.join(tempfile.mkdtemp(prefix="denialguard-test-"), "audit.db")
