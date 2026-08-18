from fastapi import FastAPI
from fastapi.responses import JSONResponse
from typing import Any
import copy
import hashlib
import json
import threading

app = FastAPI()

NODES = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

PARENT = {
    "verify_data": None,
    "prepare": "verify_data",
    "train": "prepare",
    "evaluate": "train",
    "register": "evaluate",
    "publish": "register",
}

DEPS = {
    "verify_data": ["generation", "checksum"],
    "prepare": ["canonicalData", "prepareCode", "prepareConfig"],
    "train": ["prepareArtifact", "trainCode", "trainConfig", "runtime"],
    "evaluate": [
        "trainArtifact",
        "canonicalData",
        "evaluateCode",
        "evaluateConfig",
    ],
    "register": ["evaluateArtifact", "schemaDigest"],
    "publish": ["registerArtifact", "publishConfig"],
}

REQUIRED_INPUTS = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

# session -> persistent state
SESSIONS: dict[str, dict[str, Any]] = {}
LOCK = threading.RLock()

MAX_SAFE_INTEGER = 9007199254740991


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256(value: Any) -> str:
    return hashlib.sha256(
        compact_json(value).encode("utf-8")
    ).hexdigest()


def safe_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= MAX_SAFE_INTEGER
    )


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def conflict(code: str):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


def valid_inputs(inputs: Any) -> bool:
    if not isinstance(inputs, dict):
        return False

    return all(
        nonempty_string(inputs.get(name))
        for name in REQUIRED_INPUTS
    )


def new_node_states():
    return {
        node: {
            "status": None,
            "attempt": None,
            "artifact": None,
            "eventIds": [],
            "startEventId": None,
        }
        for node in NODES
    }


def make_cache_key(
    node: str,
    inputs: dict[str, Any],
    artifacts: dict[str, str | None],
):
    deps = {}

    for name in DEPS[node]:
        if name.endswith("Artifact"):
            deps[name] = artifacts.get(name)
        else:
            deps[name] = inputs[name]

    if node == "verify_data":
        values = [
            inputs["generation"],
            inputs["checksum"],
        ]

    elif node == "prepare":
        values = [
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ]

    elif node == "train":
        values = [
            artifacts.get("prepareArtifact"),
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ]

    elif node == "evaluate":
        values = [
            artifacts.get("trainArtifact"),
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ]

    elif node == "register":
        values = [
            artifacts.get("evaluateArtifact"),
            inputs["schemaDigest"],
        ]

    else:
        values = [
            artifacts.get("registerArtifact"),
            inputs["publishConfig"],
        ]

    # Downstream key is null until parent is reusable.
    if any(value is None for value in values):
        deps["cacheKey"] = None
        return None, deps

    deps["cacheKey"] = sha256(values)
    return deps["cacheKey"], deps


def node_context(sess: dict[str, Any], node: str):
    """
    Determine the current key and state for a node.

    The artifact map is built strictly in DAG order, so a child cannot
    obtain a key until its parent is reusable.
    """
    artifacts: dict[str, str | None] = {}

    for current in NODES:
        parent = PARENT[current]

        if parent is not None:
            parent_key, _ = make_cache_key(
                parent,
                sess["inputs"],
                artifacts,
            )

            parent_artifact = None

            if (
                parent_key is not None
                and parent_key in sess["cache"]
            ):
                parent_artifact = sess["cache"][parent_key]["artifact"]

            elif (
                sess["states"][parent]["status"]
                == "succeeded"
            ):
                parent_artifact = sess["states"][parent]["artifact"]

            artifacts[parent + "Artifact"] = parent_artifact

        key, deps = make_cache_key(
            current,
            sess["inputs"],
            artifacts,
        )

        state = sess["states"][current]

        cache = (
            sess["cache"].get(key)
            if key is not None
            else None
        )

        if current == node:
            return key, deps, state, cache

        if cache is not None:
            artifacts[current + "Artifact"] = cache["artifact"]

        elif state["status"] == "succeeded":
            artifacts[current + "Artifact"] = state["artifact"]

        else:
            artifacts[current + "Artifact"] = None

    raise RuntimeError("unknown node")


def structurally_valid_event(event: Any) -> bool:
    fields = {
        "eventId",
        "revision",
        "node",
        "attempt",
        "status",
        "key",
        "artifactDigest",
        "receiptId",
    }

    if not isinstance(event, dict):
        return False

    if set(event.keys()) != fields:
        return False

    if not nonempty_string(event["eventId"]):
        return False

    if not safe_positive_integer(event["revision"]):
        return False

    if not isinstance(event["node"], str):
        return False

    # Invalid attempts are ignored later, but must still be an integer.
    if not isinstance(event["attempt"], int) or isinstance(
        event["attempt"], bool
    ):
        return False

    if not isinstance(event["status"], str):
        return False

    for field in (
        "key",
        "artifactDigest",
        "receiptId",
    ):
        value = event[field]
        if value is not None and not isinstance(value, str):
            return False

    return True


def event_semantics_valid(event: dict[str, Any]) -> bool:
    status = event["status"]

    if status not in {
        "started",
        "succeeded",
        "retryable_failed",
        "terminal_failed",
    }:
        return False

    if not safe_positive_integer(event["attempt"]):
        return False

    if status == "succeeded":
        if not nonempty_string(event["artifactDigest"]):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

    node = event["node"]

    if status == "succeeded" and node in {
        "register",
        "publish",
    }:
        expected = f"receipt:{node}:{event['key']}"

        if event["receiptId"] != expected:
            return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


def process_event(
    sess: dict[str, Any],
    event: dict[str, Any],
):
    """
    Returns:
      accepted
      ignored
      EVENT_ID_CONFLICT
      EVIDENCE_CONFLICT
      STATUS_CONFLICT
    """

    event_id = event["eventId"]
    canonical = compact_json(event)

    # Event IDs already consumed in this session are globally bound.
    if event_id in sess["events"]:
        if sess["events"][event_id] == canonical:
            return "ignored"

        return "EVENT_ID_CONFLICT"

    # Wrong revision or node is explicitly ignored.
    if (
        event["revision"] != sess["revision"]
        or event["node"] not in NODES
    ):
        return "ignored"

    # Invalid status / attempt / artifact / receipt is ignored.
    if not event_semantics_valid(event):
        return "ignored"

    node = event["node"]

    key, _, state, cache = node_context(
        sess,
        node,
    )

    # Wrong key or unavailable parent.
    if key is None or event["key"] != key:
        return "ignored"

    # Immutable successful cache.
    if cache is not None:
        if (
            event["status"] == "succeeded"
            and event["artifactDigest"]
            != cache["artifact"]
        ):
            return "EVIDENCE_CONFLICT"

        return "STATUS_CONFLICT"

    previous = state["status"]
    previous_attempt = state["attempt"]
    attempt = event["attempt"]
    status = event["status"]

    # No previous state:
    # only started(1) can begin execution.
    if previous is None:
        if status == "started" and attempt == 1:
            state["status"] = "started"
            state["attempt"] = 1
            state["artifact"] = None
            state["eventIds"] = [event_id]
            state["startEventId"] = event_id

            sess["events"][event_id] = canonical

            return "accepted"

        return "ignored"

    # started(n) -> completion(n)
    if previous == "started":
        if (
            attempt == previous_attempt
            and status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            if status == "succeeded":
                artifact = event["artifactDigest"]

                state["status"] = "succeeded"
                state["artifact"] = artifact
                state["eventIds"] = (
                    state["eventIds"] + [event_id]
                )

                # First successful evidence permanently binds
                # this content-addressed key to the artifact.
                sess["cache"][key] = {
                    "artifact": artifact,
                    "eventId": event_id,
                }

            elif status == "retryable_failed":
                state["status"] = "retryable_failed"
                state["artifact"] = None
                state["eventIds"] = (
                    state["eventIds"] + [event_id]
                )

            else:
                state["status"] = "terminal_failed"
                state["artifact"] = None
                state["eventIds"] = (
                    state["eventIds"] + [event_id]
                )

            sess["events"][event_id] = canonical

            return "accepted"

        if attempt < previous_attempt:
            return "ignored"

        return "STATUS_CONFLICT"

    # retryable_failed(n) -> started(n+1)
    if previous == "retryable_failed":
        if (
            status == "started"
            and attempt == previous_attempt + 1
        ):
            state["status"] = "started"
            state["attempt"] = attempt
            state["artifact"] = None
            state["eventIds"] = (
                state["eventIds"] + [event_id]
            )
            state["startEventId"] = event_id

            sess["events"][event_id] = canonical

            return "accepted"

        if attempt < previous_attempt:
            return "ignored"

        return "STATUS_CONFLICT"

    # Terminal states cannot transition.
    if previous == "terminal_failed":
        return "STATUS_CONFLICT"

    # Successful current state is immutable.
    if previous == "succeeded":
        return "STATUS_CONFLICT"

    return "ignored"


def build_response(
    sess: dict[str, Any],
    accepted_ids: list[str],
    ignored_ids: list[str],
):
    result_nodes = []

    terminal: dict[str, bool] = {}
    pending: dict[str, bool] = {}

    for node in NODES:
        parent = PARENT[node]

        if parent is None:
            upstream_terminal = False
            upstream_pending = False
        else:
            upstream_terminal = terminal.get(
                parent,
                False,
            )
            upstream_pending = pending.get(
                parent,
                False,
            )

        key, deps, state, cache = node_context(
            sess,
            node,
        )

        if upstream_terminal:
            action = "block"
            reason = "UPSTREAM_TERMINAL"
            triggers = []

            terminal[node] = False
            pending[node] = True

        elif upstream_pending:
            action = "block"
            reason = "UPSTREAM_PENDING"
            triggers = []

            terminal[node] = False
            pending[node] = True

        elif key is None:
            # This is normally covered by upstream_pending,
            # but keep it defensive.
            action = "block"
            reason = "UPSTREAM_PENDING"
            triggers = []

            terminal[node] = False
            pending[node] = True

        elif cache is not None:
            action = "reuse"
            reason = "CACHE_HIT"
            triggers = [cache["eventId"]]

            terminal[node] = False
            pending[node] = False

        elif state["status"] == "started":
            action = "block"
            reason = "RUNNING"
            triggers = [state["startEventId"]]

            terminal[node] = False
            pending[node] = True

        elif state["status"] == "terminal_failed":
            action = "block"
            reason = "TERMINAL_FAILURE"
            triggers = [state["eventIds"][-1]]

            terminal[node] = True
            pending[node] = False

        elif state["status"] == "retryable_failed":
            action = "rerun"
            reason = "RETRYABLE_FAILURE"
            triggers = []

            terminal[node] = False
            pending[node] = False

        else:
            action = "rerun"
            reason = "CACHE_MISS"
            triggers = []

            terminal[node] = False
            pending[node] = False

        result_nodes.append(
            {
                "node": node,
                "action": action,
                "reasonCodes": [reason],
                "dependencyDigests": deps,
                "triggeringEventIds": triggers,
            }
        )

    return {
        "revision": sess["revision"],
        "acceptedEventIds": accepted_ids,
        "ignoredEventIds": ignored_ids,
        "nodes": result_nodes,
    }


@app.post("/pipeline")
def pipeline(body: Any):
    # Exact top-level request structure.
    if not isinstance(body, dict):
        return conflict("INVALID_REQUEST")

    if set(body.keys()) != {
        "session",
        "revision",
        "inputs",
        "events",
    }:
        return conflict("INVALID_REQUEST")

    session = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    if not nonempty_string(session):
        return conflict("INVALID_REQUEST")

    if not safe_positive_integer(revision):
        return conflict("INVALID_REQUEST")

    if not valid_inputs(inputs):
        return conflict("INVALID_REQUEST")

    if not isinstance(events, list):
        return conflict("INVALID_REQUEST")

    # Validate event shape before mutating anything.
    for event in events:
        if not structurally_valid_event(event):
            return conflict("INVALID_EVENT")

    with LOCK:
        existing = SESSIONS.get(session)

        # Compact canonical representation of ALL inputs,
        # including allowed extra metadata.
        input_fingerprint = compact_json(inputs)

        if existing is None:
            sess = {
                "revision": revision,
                "inputs": copy.deepcopy(inputs),
                "inputFingerprint": input_fingerprint,
                "states": new_node_states(),

                # Globally consumed event IDs within session.
                "events": {},

                # Immutable successful content-addressed evidence.
                # key -> {artifact,eventId}
                "cache": {},
            }

            SESSIONS[session] = sess

        else:
            if revision < existing["revision"]:
                # Older-revision events are ignored. Current state
                # remains untouched.
                pass

            elif revision == existing["revision"]:
                # Same revision must have byte-for-byte equivalent
                # canonical input JSON, including extra metadata.
                if (
                    input_fingerprint
                    != existing["inputFingerprint"]
                ):
                    return conflict(
                        "REVISION_CONFLICT"
                    )

            else:
                # New revision:
                # replace inputs and ephemeral execution state,
                # but preserve immutable successful cache entries.
                existing["revision"] = revision
                existing["inputs"] = copy.deepcopy(inputs)
                existing["inputFingerprint"] = (
                    input_fingerprint
                )
                existing["states"] = new_node_states()

            sess = SESSIONS[session]

        # Entire event batch is transactional.
        snapshot = copy.deepcopy(sess)

        accepted_ids = []
        ignored_ids = []

        for event in events:
            outcome = process_event(
                sess,
                event,
            )

            if outcome == "accepted":
                accepted_ids.append(
                    event["eventId"]
                )

            elif outcome == "ignored":
                ignored_ids.append(
                    event["eventId"]
                )

            elif outcome in {
                "EVENT_ID_CONFLICT",
                "EVIDENCE_CONFLICT",
                "STATUS_CONFLICT",
            }:
                # Atomic rollback.
                SESSIONS[session] = snapshot
                return conflict(outcome)

        return build_response(
            sess,
            accepted_ids,
            ignored_ids,
        )


@app.get("/healthz")
def healthz():
    return {"ok": True}
