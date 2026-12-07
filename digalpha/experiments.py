"""Small immutable experiment plans and honest tracking of reused holdouts."""

import hashlib
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

from .discovery import chronological_plan
from .integrity import read_bounded_json


def register_plan(store, panel, config, definitions, data_identity, *, holdout_start=None):
    with store.lock(".experiment.lock"):
        return _register_plan_locked(store, panel, config, definitions, data_identity, holdout_start=holdout_start)


def _register_plan_locked(store, panel, config, definitions, data_identity, *, holdout_start=None):
    plan = chronological_plan(len(panel.close), config, dates=panel.close.index, holdout_start=holdout_start)
    first = str(panel.close.index[plan["holdout"][0]].date())
    last = str(panel.close.index[plan["holdout"][-1] + config.horizon + 1].date())
    return _write_plan_locked(store, asdict(config), definitions, data_identity, first, last,
                              "median development-block net Sharpe minus 0.5 times its standard deviation")


def register_study_plan(store, config, definitions, data_identity, first, last):
    """Fixed family comparison with no winner selection, registered before evaluation."""
    with store.lock(".experiment.lock"):
        return _write_plan_locked(store, config, definitions, data_identity, first, last,
                                  "No selection; report every predeclared comparison and joint uncertainty")


def record_attempt_failure(store, plan, operation, error, *, implementation_sha256=None, retrospective=False):
    """Link an observed command failure to its immutable plan; never guess outcomes."""
    from .report import save_report
    identifier = plan['plan_id']
    if not isinstance(identifier, str) or not re.fullmatch(r'plan-[0-9a-f]{16}', identifier):
        raise ValueError('Invalid local experiment plan identifier.')
    path = store.root / (identifier + '.json')
    if path.name != identifier + '.json' or not identifier.startswith('plan-') or not path.is_file():
        raise ValueError('Failure record requires an existing local experiment plan.')
    if path.is_symlink() or path.stat().st_size > 128 * 1024:
        raise ValueError('Invalid experiment plan file.')
    record = {'kind': 'experiment_attempt_failure', 'experiment_plan': {'plan_id': identifier},
              'operation': operation, 'error_type': type(error).__name__, 'error_summary': str(error)[:2000],
              'implementation_sha256': implementation_sha256,
              'recording_mode': 'retrospective_observed_failure' if retrospective else 'automatic_exception_record',
              'status': 'command_ended_with_error',
              'limitations': ['A command error is not evidence that every candidate is economically invalid.',
                              'The recording timestamp is not a reconstructed historical failure timestamp.',
                              'Any earlier result files and the original plan remain unchanged.']}
    return save_report(store, record)


def _domain(identity):
    if identity.get("research_domain"):
        return identity["research_domain"]
    if "mba.tuck.dartmouth.edu" in identity.get("url", ""):
        return "us_equity"
    return None


def _write_plan_locked(store, config, definitions, data_identity, first, last, rule):
    if first > last:
        raise ValueError("Invalid holdout range.")
    if "source_scope" in data_identity:
        scope = data_identity["source_scope"]
    elif "url" in data_identity:
        scope = data_identity["url"]
    else:
        scope = json.dumps(data_identity, sort_keys=True)
    scope_hash = hashlib.sha256(scope.encode()).hexdigest()
    previous, related = [], []
    domain = _domain(data_identity)
    for path in store.root.glob("plan-*.json"):
        old, _ = read_bounded_json(path, maximum=128*1024)
        if first <= old["holdout_last_exit"] and last >= old["holdout_first_signal"]:
            if old["data_scope_hash"] == scope_hash:
                previous.append(old["plan_id"])
            elif domain is not None and domain == _domain(old["data_identity"]):
                related.append(old["plan_id"])
    identifier = "plan-" + uuid4().hex[:16]
    record = {
        "plan_id": identifier, "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_scope_hash": scope_hash, "data_identity": data_identity,
        "config": config,
        "candidate_definitions": {name: {key: value for key, value in definition.items() if key != "fit_trace"}
                                  for name, definition in definitions.items()},
        "holdout_first_signal": first, "holdout_last_exit": last,
        "selection_rule": rule,
        "prior_overlapping_holdout_plans": previous,
        "prior_related_market_holdout_plans": related,
        "note": "Registered before running selection and holdout evaluation. Failed attempts remain in the ledger.",
    }
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    if len(payload.encode()) > 128 * 1024:
        raise ValueError("Experiment plan exceeds 128 KiB.")
    store.write_bundle({identifier + ".json": payload})
    return {"plan_id": identifier, "prior_overlapping_holdout_plans": previous,
            "prior_related_market_holdout_plans": related,
            "freshness_scope": "Plans recorded in this local store only; external prior experiments are unknown."}
