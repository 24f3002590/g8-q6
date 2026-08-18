from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from typing import Any
import copy
import hashlib
import json
import threading

app = FastAPI()

MAX_SAFE_INTEGER = 9007199254740991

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

# This is ALSO the exact order used for the SHA-256 input arrays.
DEPENDENCIES = {
    "verify_data": [
        "generation",
        "checksum",
    ],
    "prepare": [
        "canonicalData",
        "prepareCode",
        "prepareConfig",
    ],
    "train": [
        "prepareArtifact",
        "trainCode",
        "trainConfig",
        "runtime",
    ],
    "evaluate": [
        "trainArtifact",
        "canonicalData",
        "evaluateCode",
        "evaluateConfig",
    ],
    "register": [
        "evaluateArtifact",
        "schemaDigest",
    ],
    "publish": [
        "registerArtifact",
        "publishConfig",
    ],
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

SESSIONS: dict[str, dict[str, Any]] = {}
LOCK = threading.RLock()


# ============================================================
# Canonical JSON / hashing
# ============================================================

def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def array_digest(values: list[Any]) -> str:
    """
    Exact required operation:

        lowercase SHA-256
        UTF-8
        compact JSON ARRAY
        exact array ordering
    """
    payload = json.dumps(
        values,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def safe_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 1
        and value <= MAX_SAFE_INTEGER
    )


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def error(code: str):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


# ============================================================
# State
# ============================================================

def fresh_states():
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


def create_session(
    revision: int,
    inputs: dict[str, Any],
):
    return {
        "revision": revision,
        "inputs": copy.deepcopy(inputs),

        # Entire inputs object matters, including extra metadata.
        "inputFingerprint": canonical_json(inputs),

        "states": fresh_states(),

        # Globally consumed accepted event IDs for this session.
        "events": {},

        # Immutable:
        #
        # cache_key -> {
        #     artifact: artifactDigest,
        #     eventId: immutable success event ID
        # }
        "cache": {},
    }


# ============================================================
# Request validation
# ============================================================

def valid_request(body: Any) -> bool:
    if not isinstance(body, dict):
        return False

    if set(body.keys()) != {
        "session",
        "revision",
        "inputs",
        "events",
    }:
        return False

    if not nonempty_string(body["session"]):
        return False

    if not safe_positive_integer(body["revision"]):
        return False

    inputs = body["inputs"]

    if not isinstance(inputs, dict):
        return False

    for name in REQUIRED_INPUTS:
        if not nonempty_string(inputs.get(name)):
            return False

    if not isinstance(body["events"], list):
        return False

    return True


def valid_event_shape(event: Any) -> bool:
    if not isinstance(event, dict):
        return False

    if set(event.keys()) != {
        "eventId",
        "revision",
        "node",
        "attempt",
        "status",
        "key",
        "artifactDigest",
        "receiptId",
    }:
        return False

    if not nonempty_string(event["eventId"]):
        return False

    if not isinstance(event["revision"], int):
        return False

    if isinstance(event["revision"], bool):
        return False

    if not isinstance(event["node"], str):
        return False

    if not isinstance(event["attempt"], int):
        return False

    if isinstance(event["attempt"], bool):
        return False

    if not isinstance(event["status"], str):
        return False

    if (
        event["key"] is not None
        and not isinstance(event["key"], str)
    ):
        return False

    if (
        event["artifactDigest"] is not None
        and not isinstance(event["artifactDigest"], str)
    ):
        return False

    if (
        event["receiptId"] is not None
        and not isinstance(event["receiptId"], str)
    ):
        return False

    return True


def valid_event_semantics(event: dict[str, Any]) -> bool:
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

    # Success requires artifact.
    if status == "succeeded":
        if not nonempty_string(event["artifactDigest"]):
            return False

    # Every non-success status requires null artifact.
    else:
        if event["artifactDigest"] is not None:
            return False

    # Register/publish successful event requires exact receipt.
    if event["node"] in {"register", "publish"}:
        if status == "succeeded":
            expected = (
                f"receipt:{event['node']}:{event['key']}"
            )

            if event["receiptId"] != expected:
                return False
        elif event["receiptId"] is not None:
            return False

    # Every other event requires null receipt.
    else:
        if event["receiptId"] is not None:
            return False

    return True


# ============================================================
# Cache / dependency resolver
# ============================================================

def resolve_dag(sess: dict[str, Any]):
    """
    Resolve nodes strictly in DAG order.

    IMPORTANT:
    - A node's key is calculated from exactly the specified array.
    - The parent Artifact value is available ONLY after an immutable
      successful cache entry exists for the parent.
    - A transient state artifact is NEVER used to calculate a child key.
    """

    result = {}

    # These are ONLY reusable immutable artifacts.
    artifacts = {}

    for node in NODES:

        dependency_names = DEPENDENCIES[node]

        values = []

        for name in dependency_names:

            if name.endswith("Artifact"):
                # Parent artifact is present only after the parent
                # has an immutable successful cache entry.
                value = artifacts.get(name)
            else:
                value = sess["inputs"].get(name)

            values.append(value)

        # Parent-gated key.
        #
        # If any artifact dependency is unavailable, this node
        # has no current key yet.
        if any(value is None for value in values):
            key = None
        else:
            key = array_digest(values)

        dependency_digests = {}

        # Preserve the exact named dependency order.
        for name, value in zip(
            dependency_names,
            values,
        ):
            dependency_digests[name] = value

        dependency_digests["cacheKey"] = key

        cache_entry = None

        if key is not None:
            cache_entry = sess["cache"].get(key)

        result[node] = {
            "key": key,
            "dependencyDigests": dependency_digests,
            "cache": cache_entry,
        }

        # THIS is the only path that unlocks the child.
        if cache_entry is not None:
            artifacts[node + "Artifact"] = (
                cache_entry["artifact"]
            )

    return result


# ============================================================
# Event processor
# ============================================================

def process_event(
    sess: dict[str, Any],
    event: dict[str, Any],
):
    event_id = event["eventId"]
    event_json = canonical_json(event)

    # --------------------------------------------------------
    # Global event identity.
    # --------------------------------------------------------

    if event_id in sess["events"]:

        if sess["events"][event_id] == event_json:
            return "ignored"

        return "EVENT_ID_CONFLICT"

    # --------------------------------------------------------
    # Wrong revision.
    # --------------------------------------------------------

    if event["revision"] != sess["revision"]:
        return "ignored"

    # --------------------------------------------------------
    # Wrong node.
    # --------------------------------------------------------

    node = event["node"]

    if node not in NODES:
        return "ignored"

    # --------------------------------------------------------
    # Invalid semantic data is ignored.
    # --------------------------------------------------------

    if not valid_event_semantics(event):
        return "ignored"

    # --------------------------------------------------------
    # Resolve CURRENT key.
    # --------------------------------------------------------

    dag = resolve_dag(sess)
    ctx = dag[node]

    current_key = ctx["key"]
    cache_entry = ctx["cache"]

    # Parent isn't reusable yet.
    if current_key is None:
        return "ignored"

    # Event belongs to an obsolete content key.
    if event["key"] != current_key:
        return "ignored"

    # --------------------------------------------------------
    # Immutable cache.
    # --------------------------------------------------------

    if cache_entry is not None:

        if (
            event["status"] == "succeeded"
            and event["artifactDigest"]
            != cache_entry["artifact"]
        ):
            return "EVIDENCE_CONFLICT"

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Current revision's transient state.
    # --------------------------------------------------------

    state = sess["states"][node]

    previous = state["status"]
    previous_attempt = state["attempt"]

    incoming_status = event["status"]
    incoming_attempt = event["attempt"]

    # --------------------------------------------------------
    # No state.
    # --------------------------------------------------------

    if previous is None:

        # Only started(1).
        if (
            incoming_status == "started"
            and incoming_attempt == 1
        ):
            state["status"] = "started"
            state["attempt"] = 1
            state["artifact"] = None
            state["eventIds"].append(event_id)
            state["startEventId"] = event_id

            sess["events"][event_id] = event_json

            return "accepted"

        # Success without start, retry attempt without start, etc.
        # are ignored.
        return "ignored"

    # --------------------------------------------------------
    # started(n)
    # --------------------------------------------------------

    if previous == "started":

        if incoming_attempt < previous_attempt:
            return "ignored"

        if (
            incoming_attempt == previous_attempt
            and incoming_status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            state["eventIds"].append(event_id)
            sess["events"][event_id] = event_json

            if incoming_status == "succeeded":

                artifact = event["artifactDigest"]

                state["status"] = "succeeded"
                state["artifact"] = artifact

                # First immutable evidence wins.
                sess["cache"][current_key] = {
                    "artifact": artifact,
                    "eventId": event_id,
                }

            elif incoming_status == "retryable_failed":

                state["status"] = "retryable_failed"
                state["artifact"] = None

            else:

                state["status"] = "terminal_failed"
                state["artifact"] = None

            return "accepted"

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # retryable_failed(n)
    # --------------------------------------------------------

    if previous == "retryable_failed":

        if incoming_attempt < previous_attempt:
            return "ignored"

        if (
            incoming_status == "started"
            and incoming_attempt == previous_attempt + 1
        ):
            state["status"] = "started"
            state["attempt"] = incoming_attempt
            state["artifact"] = None
            state["eventIds"].append(event_id)
            state["startEventId"] = event_id

            sess["events"][event_id] = event_json

            return "accepted"

        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Terminal cannot transition.
    # --------------------------------------------------------

    if previous == "terminal_failed":
        return "STATUS_CONFLICT"

    # --------------------------------------------------------
    # Success is immutable.
    # --------------------------------------------------------

    if previous == "succeeded":
        return "STATUS_CONFLICT"

    return "STATUS_CONFLICT"


# ============================================================
# Response
# ============================================================

def make_response(
    sess: dict[str, Any],
    accepted: list[str],
    ignored: list[str],
):
    dag = resolve_dag(sess)

    terminal = {}
    pending = {}

    nodes = []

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

        state = sess["states"][node]
        context = dag[node]

        cache_entry = context["cache"]

        # ------------------------------------------------------
        # Terminal ancestor.
        # ------------------------------------------------------

        if upstream_terminal:

            action = "block"
            reason = "UPSTREAM_TERMINAL"
            triggers = []

            terminal[node] = False
            pending[node] = True

        # ------------------------------------------------------
        # Pending ancestor.
        # ------------------------------------------------------

        elif upstream_pending:

            action = "block"
            reason = "UPSTREAM_PENDING"
            triggers = []

            terminal[node] = False
            pending[node] = True

        # ------------------------------------------------------
        # Immutable cache hit.
        # ------------------------------------------------------

        elif cache_entry is not None:

            action = "reuse"
            reason = "CACHE_HIT"

            triggers = [
                cache_entry["eventId"]
            ]

            terminal[node] = False
            pending[node] = False

        # ------------------------------------------------------
        # Running.
        # ------------------------------------------------------

        elif state["status"] == "started":

            action = "block"
            reason = "RUNNING"

            triggers = [
                state["startEventId"]
            ]

            terminal[node] = False
            pending[node] = True

        # ------------------------------------------------------
        # Terminal.
        # ------------------------------------------------------

        elif state["status"] == "terminal_failed":

            action = "block"
            reason = "TERMINAL_FAILURE"

            triggers = [
                state["eventIds"][-1]
            ]

            terminal[node] = True
            pending[node] = False

        # ------------------------------------------------------
        # Retryable failure.
        # ------------------------------------------------------

        elif state["status"] == "retryable_failed":

            action = "rerun"
            reason = "RETRYABLE_FAILURE"
            triggers = []

            terminal[node] = False
            pending[node] = False

        # ------------------------------------------------------
        # No cache / no active attempt.
        # ------------------------------------------------------

        else:

            action = "rerun"
            reason = "CACHE_MISS"
            triggers = []

            terminal[node] = False
            pending[node] = False

        nodes.append(
            {
                "node": node,
                "action": action,
                "reasonCodes": [reason],
                "dependencyDigests": context[
                    "dependencyDigests"
                ],
                "triggeringEventIds": triggers,
            }
        )

    return {
        "revision": sess["revision"],
        "acceptedEventIds": accepted,
        "ignoredEventIds": ignored,
        "nodes": nodes,
    }


# ============================================================
# POST /pipeline
# ============================================================

@app.post("/pipeline")
async def pipeline(request: Request):

    # Raw JSON parsing avoids FastAPI-generated 422 responses.
    try:
        body = await request.json()
    except Exception:
        return error("INVALID_REQUEST")

    if not valid_request(body):
        return error("INVALID_REQUEST")

    session = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # Structural invalid event => INVALID_EVENT.
    for event in events:
        if not valid_event_shape(event):
            return error("INVALID_EVENT")

    with LOCK:

        sess = SESSIONS.get(session)

        # ======================================================
        # New session.
        # ======================================================

        if sess is None:

            sess = create_session(
                revision,
                inputs,
            )

            SESSIONS[session] = sess

        # ======================================================
        # Same revision.
        # ======================================================

        elif revision == sess["revision"]:

            fingerprint = canonical_json(inputs)

            if (
                fingerprint
                != sess["inputFingerprint"]
            ):
                return error("REVISION_CONFLICT")

        # ======================================================
        # Newer revision.
        # ======================================================

        elif revision > sess["revision"]:

            # Preserve immutable cache.
            preserved_cache = sess["cache"]

            sess["revision"] = revision
            sess["inputs"] = copy.deepcopy(inputs)
            sess["inputFingerprint"] = (
                canonical_json(inputs)
            )

            # Clear attempt/terminal/current execution state.
            sess["states"] = fresh_states()

            # Successful content-addressed evidence survives.
            sess["cache"] = preserved_cache

        # ======================================================
        # Older revision.
        # ======================================================

        else:

            # Well-formed events from older revisions are ignored.
            ignored = [
                event["eventId"]
                for event in events
                if (
                    isinstance(event, dict)
                    and isinstance(
                        event.get("eventId"),
                        str,
                    )
                )
            ]

            return make_response(
                sess,
                [],
                ignored,
            )

        # ======================================================
        # Atomic event batch.
        # ======================================================

        snapshot = copy.deepcopy(sess)

        accepted = []
        ignored = []

        for event in events:

            result = process_event(
                sess,
                event,
            )

            if result == "accepted":

                accepted.append(
                    event["eventId"]
                )

            elif result == "ignored":

                ignored.append(
                    event["eventId"]
                )

            else:

                # Any conflict rolls back the entire batch.
                sess = snapshot
                SESSIONS[session] = sess

                return error(result)

        return make_response(
            sess,
            accepted,
            ignored,
        )


# ============================================================
# Health
# ============================================================

@app.get("/healthz")
def healthz():
    return {"ok": True}
