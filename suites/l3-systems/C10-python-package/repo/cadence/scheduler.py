"""A small in-memory job scheduler driven by explicit clock ticks.

The scheduler never reads the system clock: callers pass the current
:class:`~cadence.civil.DateTime` to :meth:`Scheduler.tick`, which returns
the ``(job name, scheduled time)`` pairs that became due, oldest first.

State can be saved with :meth:`Scheduler.dump` (a JSON string) and restored
with :meth:`Scheduler.load`.  Rules are stored in canonical text form (see
:func:`cadence.serialize.to_string`) together with each job's last run; on
load, the next run of a job is recomputed as the first occurrence after its
last run (or the first occurrence overall if it never ran).
"""

import json

from .civil import parse_datetime
from .engine import Schedule
from .errors import ScheduleError
from .parser import parse_rule
from .rule import Rule
from .serialize import to_string

#: Upper bound on occurrences a single job may emit during one tick.
MAX_CATCH_UP = 100

STATE_VERSION = 1


class Job:
    def __init__(self, name, schedule):
        self.name = name
        self.schedule = schedule
        self.last_run = None
        self.next_run = schedule.first()
        self.paused = False
        self.runs = 0

    @property
    def rule(self):
        return self.schedule.rule

    def upcoming(self, n):
        """The next ``n`` scheduled times starting with :attr:`next_run`."""
        out = []
        current = self.next_run
        while current is not None and len(out) < n:
            out.append(current)
            current = self.schedule.next_after(current)
        return out

    def __repr__(self):
        return "Job(%r, next_run=%r)" % (self.name, self.next_run)


class Scheduler:
    def __init__(self, registry=None):
        self.registry = registry
        self._jobs = {}

    # -- job management ----------------------------------------------
    def add(self, name, rule):
        """Register a job; ``rule`` is rule text or a :class:`Rule`."""
        if not name or not isinstance(name, str):
            raise ScheduleError("job name must be a non-empty string")
        if name in self._jobs:
            raise ScheduleError("job %r already exists" % name)
        if isinstance(rule, str):
            rule = parse_rule(rule)
        if not isinstance(rule, Rule):
            raise TypeError("rule must be text or a Rule")
        job = Job(name, Schedule(rule, self.registry))
        self._jobs[name] = job
        return job

    def remove(self, name):
        self._job(name)
        del self._jobs[name]

    def _job(self, name):
        try:
            return self._jobs[name]
        except KeyError:
            raise ScheduleError("no job named %r" % name) from None

    def job(self, name):
        return self._job(name)

    def jobs(self):
        return list(self._jobs.values())

    def pause(self, name):
        self._job(name).paused = True

    def resume(self, name, now=None):
        """Un-pause a job.  With ``now``, occurrences up to ``now`` are skipped."""
        job = self._job(name)
        job.paused = False
        if now is not None and job.next_run is not None and job.next_run <= now:
            job.next_run = job.schedule.next_after(now)

    # -- running -----------------------------------------------------
    def next_due(self):
        """Earliest ``next_run`` among active jobs, or ``None``."""
        times = [j.next_run for j in self._jobs.values()
                 if not j.paused and j.next_run is not None]
        return min(times) if times else None

    def tick(self, now):
        """Fire everything due at or before ``now``; return ``[(name, time)]``."""
        fired = []
        for job in self._jobs.values():
            if job.paused:
                continue
            emitted = 0
            while job.next_run is not None and job.next_run <= now:
                if emitted >= MAX_CATCH_UP:
                    break
                fired.append((job.next_run, job.name))
                job.last_run = job.next_run
                job.runs += 1
                emitted += 1
                job.next_run = job.schedule.next_after(job.last_run)
        fired.sort()
        return [(name, when) for when, name in fired]

    # -- persistence -------------------------------------------------
    def dump(self):
        jobs = []
        for job in self._jobs.values():
            jobs.append({
                "name": job.name,
                "rule": to_string(job.rule),
                "last_run": None if job.last_run is None else job.last_run.compact(),
                "paused": job.paused,
                "runs": job.runs,
            })
        return json.dumps({"version": STATE_VERSION, "jobs": jobs}, sort_keys=True)

    @classmethod
    def load(cls, text, registry=None):
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ScheduleError("corrupt scheduler state: %s" % exc) from None
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            raise ScheduleError("unsupported scheduler state")
        scheduler = cls(registry)
        for entry in data.get("jobs", []):
            job = scheduler.add(entry["name"], entry["rule"])
            job.paused = bool(entry.get("paused", False))
            job.runs = int(entry.get("runs", 0))
            if entry.get("last_run"):
                job.last_run = parse_datetime(entry["last_run"])
                job.next_run = job.schedule.next_after(job.last_run)
        return scheduler
