"""SQLite persistence: tokens, leases (also the usage ledger), jobs, pool."""
from __future__ import annotations

import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS tokens(
  hash TEXT PRIMARY KEY, user TEXT NOT NULL, agent TEXT NOT NULL, container TEXT,
  created REAL NOT NULL, expires REAL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS leases(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, agent TEXT NOT NULL,
  gpus INTEGER NOT NULL, hours REAL NOT NULL, purpose TEXT, state TEXT NOT NULL,
  gpu_uuids TEXT NOT NULL DEFAULT '[]', priority REAL NOT NULL DEFAULT 0,
  created REAL NOT NULL, granted REAL, expires REAL, ended REAL, end_reason TEXT,
  extensions INTEGER NOT NULL DEFAULT 0, last_active REAL);
CREATE INDEX IF NOT EXISTS leases_state ON leases(state);
CREATE INDEX IF NOT EXISTS leases_user ON leases(user, agent);
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, lease_id INTEGER NOT NULL, user TEXT NOT NULL,
  agent TEXT NOT NULL, argv TEXT NOT NULL, cwd TEXT, detach INTEGER NOT NULL,
  state TEXT NOT NULL, exit_code INTEGER, created REAL NOT NULL, ended REAL,
  container TEXT, error TEXT);
CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(lease_id);
CREATE TABLE IF NOT EXISTS pool(uuid TEXT PRIMARY KEY, idx INTEGER, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS gpu_samples(t REAL NOT NULL, uuid TEXT NOT NULL, util INTEGER, mem_mib INTEGER,
  lease_id INTEGER, job INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS gpu_samples_t ON gpu_samples(t);
"""

ACTIVE = ("granted",)
OPEN = ("queued", "granted")


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, isolation_level=None)  # autocommit
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self._add_column("tokens", "host", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("jobs", "notify_signal", "TEXT")
        self._add_column("jobs", "notify_before", "REAL")
        self._add_column("jobs", "notified_expires", "REAL")
        # claim deadline + notices (older rows count as claimed and already notified)
        self._add_column("leases", "assigned", "REAL", "UPDATE leases SET assigned=granted")
        self._add_column("leases", "claimed", "REAL", "UPDATE leases SET claimed=granted")
        self._add_column("leases", "missed_claims", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("leases", "queued_at", "REAL", "UPDATE leases SET queued_at=created")
        self._add_column("leases", "notified_key", "TEXT", "UPDATE leases SET notified_key=state || ':0'")
        # foreign processes on a granted lease's GPUs (other users, other containers)
        self._add_column("leases", "foreign_since", "REAL")       # start of the current episode, NULL if none
        self._add_column("leases", "foreign_json", "TEXT")        # per-GPU details of the current episode
        self._add_column("leases", "foreign_notified", "REAL")    # foreign_since the agent was last told about
        self._add_column("leases", "contended_s", "REAL NOT NULL DEFAULT 0")  # total seconds shared
        self._add_column("jobs", "snapshot", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("jobs", "snapshot_s", "REAL")
        self._add_column("leases", "sandbox", "TEXT")  # requesting sandbox container; NULL = host token (cooperative)
        # submitted jobs (gpurun submit): the lease exists only to run this job, which starts when it is granted
        self._add_column("leases", "autorun_job", "INTEGER")
        self._add_column("jobs", "started", "REAL", "UPDATE jobs SET started=created")  # NULL while queued
        # what the agent asked for (NULL: the scheduler picks): backends (JSON list) and a GPU type
        self._add_column("leases", "want_backends", "TEXT")
        self._add_column("leases", "want_gpu_type", "TEXT")
        # seconds between 'starting' and 'running' (a rented machine's boot, copying the working directory)
        self._add_column("jobs", "setup_s", "REAL")
        # fault tolerance: how often a submitted job was rerun after its machine was lost, and why (last time)
        self._add_column("jobs", "attempts", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("jobs", "retry_reason", "TEXT")
        # endpoints: ports a lease declares up front (JSON list; Modal / Daytona open them at machine creation), ports
        # a job exposes (JSON list), and the job's endpoints (JSON: port -> {state, url, how it is reached, ...})
        self._add_column("leases", "ports", "TEXT")
        self._add_column("jobs", "expose", "TEXT")
        self._add_column("jobs", "endpoints", "TEXT")
        # images: the named image a lease's machine (or local job) runs, from its backend's `images` (NULL: the default)
        self._add_column("leases", "image", "TEXT")
        # dollars (gpulake.spend): the lease's rate for all its GPUs (NULL: not known yet) and where it came from
        # (config | machine | estimate); a note when a USD cap cut the lease short, and whether the agent was told
        self._add_column("leases", "usd_per_hour", "REAL")
        self._add_column("leases", "usd_rate_src", "TEXT")
        self._add_column("leases", "cap_note", "TEXT")
        self._add_column("leases", "cap_notified", "INTEGER NOT NULL DEFAULT 0")
        # one-time charges of the machine rented for this lease (Vast.ai hosts bill the image and weight download)
        self._add_column("leases", "usd_once", "REAL")
        # a lease a program runs for its agent (a model server): how it is given back. Its release and its jobs' stop
        # need the caller to say so (managed=1), so that an agent tidying up does not end it by accident
        self._add_column("leases", "managed", "TEXT")
        # jobs without a workspace (gpulake.files): a host token's, or `workspace: false`. They run on remote machines
        # only (machine_only: the lease of such a submitted job), take an uploaded tar (files: its id) and bring back
        # `outputs` (JSON list of paths; outputs_info: what came back)
        self._add_column("leases", "machine_only", "INTEGER NOT NULL DEFAULT 0")
        self._add_column("jobs", "workspace", "INTEGER NOT NULL DEFAULT 1")
        self._add_column("jobs", "files", "TEXT")
        self._add_column("jobs", "outputs", "TEXT")
        self._add_column("jobs", "outputs_info", "TEXT")
        self.db.execute("CREATE TABLE IF NOT EXISTS uploads(id TEXT PRIMARY KEY, user TEXT NOT NULL, agent TEXT NOT NULL, "
                        "path TEXT NOT NULL, bytes INTEGER NOT NULL, entries INTEGER NOT NULL, created REAL NOT NULL, "
                        "used REAL)")
        # USD caps set by an admin: per agent (agent = its name; set with the agent's token) or per user (agent '')
        self.db.execute("CREATE TABLE IF NOT EXISTS usd_caps(user TEXT NOT NULL, agent TEXT NOT NULL, usd REAL NOT NULL, "
                        "window REAL NOT NULL DEFAULT 0, since REAL NOT NULL, PRIMARY KEY(user, agent))")

    def _add_column(self, table: str, col: str, decl: str, backfill: str | None = None):
        if col not in {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}:
            self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            if backfill:
                self.db.execute(backfill)

    def q(self, sql, *args):
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def one(self, sql, *args):
        r = self.db.execute(sql, args).fetchone()
        return dict(r) if r else None

    def x(self, sql, *args) -> int:
        return self.db.execute(sql, args).lastrowid

    # ---- leases
    @staticmethod
    def _lease(r):
        if r is not None:
            r["gpu_uuids"] = json.loads(r["gpu_uuids"])
        return r

    def lease(self, lid: int):
        return self._lease(self.one("SELECT * FROM leases WHERE id=?", lid))

    def leases(self, where="1", *args):
        return [self._lease(r) for r in self.q(f"SELECT * FROM leases WHERE {where} ORDER BY id", *args)]

    def update_lease(self, lid: int, **kw):
        if "gpu_uuids" in kw:
            kw["gpu_uuids"] = json.dumps(kw["gpu_uuids"])
        sets = ", ".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE leases SET {sets} WHERE id=?", (*kw.values(), lid))

    # ---- jobs
    @staticmethod
    def _job(r):
        if r is not None:
            r["argv"] = json.loads(r["argv"])
        return r

    def job(self, jid: int):
        return self._job(self.one("SELECT * FROM jobs WHERE id=?", jid))

    def jobs(self, where="1", *args):
        return [self._job(r) for r in self.q(f"SELECT * FROM jobs WHERE {where} ORDER BY id", *args)]

    def update_job(self, jid: int, **kw):
        sets = ", ".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*kw.values(), jid))
