"""Verify the audit hash chain. Exits 0 when valid, 1 when tampered or broken."""

from __future__ import annotations

import sys

from sqlalchemy import inspect

from app.core.audit import AuditLog
from app.core.config import Settings
from app.storage.db import create_engine_for, make_session_factory


def main() -> int:
    settings = Settings()
    engine = create_engine_for(settings.database_url)
    if not inspect(engine).has_table("audit_log"):
        print(f"no audit log found at {settings.database_url} (0 entries)")
        return 0
    audit = AuditLog(make_session_factory(engine))
    result = audit.verify()
    if result.valid:
        print(f"audit chain valid ({result.count} entries)")
        return 0
    print(f"audit chain INVALID: first bad seq={result.first_bad_seq} (entries={result.count})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
