"""Content-free, model-scoped inventory. Never accept a path from a request."""

import asyncio
import hashlib
import time
from collections import Counter


def public_id(label):
    return hashlib.sha256(str(label).encode()).hexdigest()[:20]


def scan(manager, name):
    if name == manager.fleet:
        from cache_deployment import deployed_store

        store = deployed_store()
        usage = store.get("label_usage", {})
        rows = []
        for label in store["labels"]:
            size = usage.get(label, {})
            rows.append(
                dict(
                    id=public_id(label),
                    state=store["checks"].get(label, ["Unknown"])[0],
                    saved_tokens=store.get("saved_tokens", {}).get(label),
                    exclusive_bytes=size.get("exclusive_bytes"),
                    shared_bytes=size.get("shared_bytes"),
                )
            )
        total = sum(row["allocated"] for row in store.get("files", {}).values())
    else:
        import cache_audit

        pins = manager.cfg["contract"]
        report = cache_audit.scan(pins["cache_root"], abi=pins["data_abi"])
        total = report["totals"]["file_bytes"]
        rows = [
            dict(
                id=public_id(row["id"]),
                state=row["metadata"].get("status", "unknown")
                if row["consistent"]
                else "busy",
                file_bytes=row["totals"]["file_bytes"],
            )
            for row in report["chats"]
        ]
    return dict(
        worker=name,
        count=len(rows),
        states=dict(Counter(r["state"] for r in rows)),
        **(
            {"allocated_bytes": total}
            if name == manager.fleet
            else {"file_bytes": total}
        ),
        snapshots=rows,
    )


class Inventory:
    def __init__(self):
        self.tasks = {}
        self.expires = {}

    async def get(self, manager, name):
        t = self.tasks.get(name)
        if not t or (t.done() and self.expires.get(name, 0) <= time.monotonic()):
            t = self.tasks[name] = asyncio.create_task(
                asyncio.to_thread(scan, manager, name)
            )
            self.expires[name] = time.monotonic() + 3
            t.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )
        return dict(await asyncio.shield(t))
