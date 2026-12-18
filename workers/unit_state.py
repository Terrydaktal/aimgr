"""D-Bus service state for the read path. Lifecycle fences always query afresh."""

import asyncio
import logging
import time
from dbus_next import Message, MessageType
from dbus_next.aio import MessageBus

SYSTEMD = "org.freedesktop.systemd1"
ROOT = "/org/freedesktop/systemd1"
MANAGER = SYSTEMD + ".Manager"
PROPS = "org.freedesktop.DBus.Properties"


class UnitState:
    def __init__(self, manager):
        self.manager = manager
        self.bus = None
        self.paths = {}
        self.names = {
            w[k]: n
            for n, w in manager.workers.items()
            for k in ("unit", "gpu_unit")
            if k in w
        }
        self.cached = {}
        self.probes = {}
        self.versions = dict.fromkeys(manager.workers, 0)

    def invalidate(self, name):
        self.versions[name] += 1
        self.cached.pop(name, None)
        self.manager.scheduler.notify()

    def signal(self, msg):
        if msg.message_type != MessageType.SIGNAL:
            return
        if msg.interface == PROPS and msg.member == "PropertiesChanged":
            unit = self.paths.get(msg.path)
            if not (
                {
                    "ActiveState",
                    "MainPID",
                    "InvocationID",
                    "StatusText",
                    "ExecMainStartTimestampMonotonic",
                }
                & (set(msg.body[1]) | set(msg.body[2]))
            ):
                return
        elif msg.interface == MANAGER and msg.member in ("UnitNew", "UnitRemoved"):
            unit = msg.body[0]
        else:
            return
        if unit in self.names:
            self.invalidate(self.names[unit])
            self.manager.events.publish("unit", worker=self.names[unit])

    async def call(self, dest, path, interface, method, signature="", body=None):
        msg = Message(
            destination=dest,
            path=path,
            interface=interface,
            member=method,
            signature=signature,
            body=body or [],
        )
        answer = await asyncio.wait_for(self.bus.call(msg), 1)
        if answer.message_type == MessageType.ERROR:
            raise OSError(answer.error_name)
        return answer.body

    async def connect(self):
        try:
            self.bus = await asyncio.wait_for(MessageBus().connect(), 2)
            self.bus.add_message_handler(self.signal)
            for iface in (PROPS, MANAGER):
                rule = f"type='signal',sender='{SYSTEMD}',path_namespace='{ROOT}',interface='{iface}'"
                await self.call(
                    "org.freedesktop.DBus",
                    "/org/freedesktop/DBus",
                    "org.freedesktop.DBus",
                    "AddMatch",
                    "s",
                    [rule],
                )
            await self.call(SYSTEMD, ROOT, MANAGER, "Subscribe")
            self.cached.clear()
        except Exception:
            self.close()
            logging.warning("systemd subscription unavailable, using systemctl")

    def close(self):
        if self.bus:
            self.bus.disconnect()
            self.bus = None

    async def info(self, unit, fallback):
        if self.bus and self.bus.connected:
            try:
                # GetUnit does not load an absent unit. A unit that systemd has
                # garbage-collected cannot be active.
                try:
                    (path,) = await self.call(
                        SYSTEMD, ROOT, MANAGER, "GetUnit", "s", [unit]
                    )
                except OSError as err:
                    if str(err) == SYSTEMD + ".NoSuchUnit":
                        return {
                            "ActiveState": "inactive",
                            "MainPID": "0",
                            "InvocationID": "",
                        }
                    raise
                self.paths[path] = unit
                (fields,) = await self.call(
                    SYSTEMD, path, PROPS, "GetAll", "s", [SYSTEMD + ".Unit"]
                )
                state = fields["ActiveState"].value
                out = {
                    "ActiveState": state,
                    "InvocationID": bytes(fields["InvocationID"].value).hex(),
                }
                if state not in ("inactive", "failed"):
                    (extra,) = await self.call(
                        SYSTEMD, path, PROPS, "GetAll", "s", [SYSTEMD + ".Service"]
                    )
                    out.update(
                        {
                            k: str(extra[k].value)
                            for k in (
                                "MainPID",
                                "StatusText",
                                "ExecMainStartTimestampMonotonic",
                            )
                            if k in extra
                        }
                    )
                return out
            except (OSError, ValueError, KeyError, TimeoutError, AttributeError):
                pass
        return await fallback(unit)

    async def read(self, name, probe):
        cached = self.cached.get(name)
        if cached and cached[0] > time.monotonic():
            return dict(cached[1])
        key = (name, self.versions[name])
        task = self.probes.get(key)
        if not task:

            async def update():
                try:
                    row = await probe(name)
                    if (
                        self.versions[name] == key[1]
                        and name not in self.manager.transition
                    ):
                        ttl = (
                            0.25
                            if row.get("state", row.get("worker_state"))
                            in ("ready", "offline", "idle")
                            else 0.05
                        )
                        self.cached[name] = (time.monotonic() + ttl, row)
                    return row
                finally:
                    self.probes.pop(key, None)

            task = self.probes[key] = asyncio.create_task(update())
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return dict(await asyncio.shield(task))
