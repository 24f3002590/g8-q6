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

# Exact dependency/input order required by the specification.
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


# ---------------------------------------------------------------------
# Persistent process state
# ---------------------------------------------------------------------

# session -> {
#     revision,
#     inputs,
#     inputFingerprint,
#     states,
#     events,
#     cache
# }
#
# This survives normal HTTP requests while the process is alive and
# is isolated by session.
SESSIONS: dict[str, dict[str, Any]] = {}

LOCK = threading.RLock()


# ---------------------------------------------------------------------
# JSON / hashing helpers
# ---------------------------------------------------------------------

def compact_json(value: Any) -> str:
    """
    Canonical compact JSON representation.

    sort_keys=True is important for comparing JSON objects where
    property ordering should not create a false revision/event conflict.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_array(values: list[Any]) -> str:
    """
    SHA-256 over UTF-8 compact JSON ARRAY.
    """
    encoded = json.dumps(
        values,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def safe_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= MAX_SAFE_INTEGER
    )


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def error_response(code: str):
    return JSONResponse(
        status_code=409,
        content={"error": code},
    )


# ---------------------------------------------------------------------
# State creation
# ---------------------------------------------------------------------

def fresh_node_states():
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


def new_session(
    revision: int,
    inputs: dict[str, Any],
):
    return {
        "revision": revision,
        "inputs": copy.deepcopy(inputs),

        # Includes ALL input metadata, not just the 12 required fields.
        "inputFingerprint": compact_json(inputs),

        # Ephemeral state for the current revision.
        "states": fresh_node_states(),

        # eventId -> canonical event JSON
        #
        # Only accepted events are placed here.
        # Ignored old/wrong-revision events do not consume IDs.
        "events": {},

        # Immutable content-addressed success evidence:
        #
        # cacheKey -> {
        #     "artifact": "...",
        #     "eventId": "..."
        # }
        "cache": {},
    }


# ---------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------

def valid_request_shape(body: Any) -> bool:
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


def valid_event_structure(event: Any) -> bool:
    """
    Validate only the structural shape.

    Semantic invalidity of status/attempt/artifact/receipt is handled
    separately because the specification says those events are ignored.
    """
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

    if not isinstance(event["revision"], int) or isinstance(
        event["revision"],
        bool,
    ):
        return False

    if not isinstance(event["node"], str):
        return False

    if not isinstance(event["status"], str):
        return False

    # attempt is deliberately not required to be valid here.
    # Invalid attempts are ignored by the event processor.
    if not isinstance(event["attempt"], int) or isinstance(
        event["attempt"],
        bool,
    ):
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


def semantically_valid_event(event: dict[str, Any]) -> bool:
    """
    Returns False for semantically invalid events that should simply
    be ignored.
    """

    if event["status"] not in {
        "started",
        "succeeded",
        "retryable_failed",
        "terminal_failed",
    }:
        return False

    if not safe_positive_integer(event["attempt"]):
        return False

    status = event["status"]

    # Success requires an artifact.
    if status == "succeeded":
        if not nonempty_string(event["artifactDigest"]):
            return False

    # Every non-success status requires null artifact.
    else:
        if event["artifactDigest"] is not None:
            return False

    node = event["node"]

    # Register/publish successful events require the exact receipt.
    if node in {"register", "publish"}:
        if status == "succeeded":
            expected = f"receipt:{node}:{event['key']}"

            if event["receiptId"] != expected:
                return False
        else:
            if event["receiptId"] is not None:
                return False

    # All other events require null receipt.
    else:
        if event["receiptId"] is not None:
            return False

    return True


# ---------------------------------------------------------------------
# DAG / cache computation
# ---------------------------------------------------------------------

def build_contexts(sess: dict[str, Any]):
    """
    Build every node's dependency values in exact DAG order.

    Critical rule:
        A parent artifact becomes available ONLY from an immutable
        successful cache entry for the parent's current key.

    Therefore a downstream key is None until its parent is reusable.
    """

    contexts = {}

    # Artifacts that are actually reusable for this revision.
    reusable_artifacts: dict[str, str | None] = {}

    for node in NODES:
        values = []

        # Exact dependency array order.
        for dependency in DEPENDENCIES[node]:

            if dependency.endswith("Artifact"):
                value = reusable_artifacts.get(dependency)
            else:
                value = sess["inputs"].get(dependency)

            values.append(value)

        # Parent gating naturally occurs because Artifact dependencies
        # are None unless the parent has an immutable cache hit.
        if any(value is None for value in values):
            cache_key = None
        else:
            cache_key = sha256_array(values)

        dependency_digests = {}

        # Preserve exact dependency order.
        for dependency, value in zip(
            DEPENDENCIES[node],
            values,
        ):
            dependency_digests[dependency] = value

        dependency_digests["cacheKey"] = cache_key

        cache_entry = None

        if cache_key is not None:
            cache_entry = sess["cache"].get(cache_key)

        contexts[node] = {
            "key": cache_key,
            "dependencyDigests": dependency_digests,
            "cache": cache_entry,
        }

        # ONLY an immutable cache success makes the artifact reusable.
        if cache_entry is not None:
            reusable_artifacts[
                node + "Artifact"
            ] = cache_entry["artifact"]
        else:
            reusable_artifacts[
                node + "Artifact"
            ] = None

    return contexts


# ---------------------------------------------------------------------
# Event processing
# ---------------------------------------------------------------------

def process_event(
    sess: dict[str, Any],
    event: dict[str, Any],
):
    """
    Returns one of:

      accepted
      ignored
      EVENT_ID_CONFLICT
      EVIDENCE_CONFLICT
      STATUS_CONFLICT
    """

    event_id = event["eventId"]
    canonical_event = compact_json(event)

    # -------------------------------------------------------------
    # Global event ID identity within this session.
    # -------------------------------------------------------------

    if event_id in sess["events"]:
        if sess["events"][event_id] == canonical_event:
            # Exact replay.
            return "ignored"

        return "EVENT_ID_CONFLICT"

    # -------------------------------------------------------------
    # Wrong revision is ignored.
    # -------------------------------------------------------------

    if event["revision"] != sess["revision"]:
        return "ignored"

    # -------------------------------------------------------------
    # Wrong node is ignored.
    # -------------------------------------------------------------

    node = event["node"]

    if node not in NODES:
        return "ignored"

    # -------------------------------------------------------------
    # Invalid semantic event is ignored.
    # -------------------------------------------------------------

    if not semantically_valid_event(event):
        return "ignored"

    # -------------------------------------------------------------
    # Calculate current parent-gated key.
    # -------------------------------------------------------------

    contexts = build_contexts(sess)
    context = contexts[node]

    current_key = context["key"]
    cache_entry = context["cache"]

    # Parent unavailable => key is null => ignore event.
    if current_key is None:
        return "ignored"

    # Event for an obsolete/different content key => ignore.
    if event["key"] != current_key:
        return "ignored"

    # -------------------------------------------------------------
    # Immutable successful cache.
    # -------------------------------------------------------------

    if cache_entry is not None:

        # Same successful key can never acquire different evidence.
        if (
            event["status"] == "succeeded"
            and event["artifactDigest"]
            != cache_entry["artifact"]
        ):
            return "EVIDENCE_CONFLICT"

        # Any other new event against an immutable success conflicts.
        return "STATUS_CONFLICT"

    # -------------------------------------------------------------
    # Current revision's transient state.
    # -------------------------------------------------------------

    state = sess["states"][node]

    previous_status = state["status"]
    previous_attempt = state["attempt"]

    incoming_status = event["status"]
    incoming_attempt = event["attempt"]

    # -------------------------------------------------------------
    # No previous state.
    # -------------------------------------------------------------

    if previous_status is None:

        # Only started(1) may initialize a node.
        if (
            incoming_status == "started"
            and incoming_attempt == 1
        ):
            state["status"] = "started"
            state["attempt"] = 1
            state["artifact"] = None
            state["eventIds"].append(event_id)
            state["startEventId"] = event_id

            sess["events"][event_id] = canonical_event

            return "accepted"

        # Completion or attempt > 1 without a start is ignored.
        return "ignored"

    # -------------------------------------------------------------
    # started(n)
    # -------------------------------------------------------------

    if previous_status == "started":

        # Lower attempts are stale.
        if incoming_attempt < previous_attempt:
            return "ignored"

        # Only the matching completion can transition.
        if (
            incoming_attempt == previous_attempt
            and incoming_status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):
            state["eventIds"].append(event_id)
            sess["events"][event_id] = canonical_event

            if incoming_status == "succeeded":

                artifact = event["artifactDigest"]

                state["status"] = "succeeded"
                state["artifact"] = artifact

                # Immutable first-success evidence.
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

        # Same/later attempt but illegal transition.
        return "STATUS_CONFLICT"

    # -------------------------------------------------------------
    # retryable_failed(n)
    # -------------------------------------------------------------

    if previous_status == "retryable_failed":

        # Lower attempt is stale.
        if incoming_attempt < previous_attempt:
            return "ignored"

        # Only started(n+1) is legal.
        if (
            incoming_status == "started"
            and incoming_attempt == previous_attempt + 1
        ):
            state["status"] = "started"
            state["attempt"] = incoming_attempt
            state["artifact"] = None
            state["eventIds"].append(event_id)
            state["startEventId"] = event_id

            sess["events"][event_id] = canonical_event

            return "accepted"

        return "STATUS_CONFLICT"

    # -------------------------------------------------------------
    # terminal_failed
    # -------------------------------------------------------------

    if previous_status == "terminal_failed":
        return "STATUS_CONFLICT"

    # -------------------------------------------------------------
    # succeeded without cache should normally be impossible because
    # success creates cache atomically. Keep it defensive.
    # -------------------------------------------------------------

    if previous_status == "succeeded":
        return "STATUS_CONFLICT"

    return "STATUS_CONFLICT"


# ---------------------------------------------------------------------
# Response generation
# ---------------------------------------------------------------------

def build_response(
    sess: dict[str, Any],
    accepted_ids: list[str],
    ignored_ids: list[str],
):
    contexts = build_contexts(sess)

    # Track whether a node is terminal or pending so descendants can
    # receive the correct upstream reason.
    terminal = {}
    pending = {}

    result_nodes = []

    for node in NODES:

        parent = PARENT[node]

        if parent is None:
            parent_terminal = False
            parent_pending = False
        else:
            parent_terminal = terminal.get(parent, False)
            parent_pending = pending.get(parent, False)

        context = contexts[node]
        cache_entry = context["cache"]
        state = sess["states"][node]

        # ---------------------------------------------------------
        # Terminal upstream has priority.
        # ---------------------------------------------------------

        if parent_terminal:

            action = "block"
            reason = "UPSTREAM_TERMINAL"
            triggering = []

            terminal[node] = False
            pending[node] = True

        # ---------------------------------------------------------
        # Pending/running upstream.
        # ---------------------------------------------------------

        elif parent_pending:

            action = "block"
            reason = "UPSTREAM_PENDING"
            triggering = []

            terminal[node] = False
            pending[node] = True

        # ---------------------------------------------------------
        # Immutable cache hit.
        # ---------------------------------------------------------

        elif cache_entry is not None:

            action = "reuse"
            reason = "CACHE_HIT"

            # Immutable successful event that created this cache entry.
            triggering = [
                cache_entry["eventId"]
            ]

            terminal[node] = False
            pending[node] = False

        # ---------------------------------------------------------
        # Current node running.
        # ---------------------------------------------------------

        elif state["status"] == "started":

            action = "block"
            reason = "RUNNING"

            triggering = [
                state["startEventId"]
            ]

            terminal[node] = False
            pending[node] = True

        # ---------------------------------------------------------
        # Current node terminal.
        # ---------------------------------------------------------

        elif state["status"] == "terminal_failed":

            action = "block"
            reason = "TERMINAL_FAILURE"

            triggering = [
                state["eventIds"][-1]
            ]

            terminal[node] = True
            pending[node] = False

        # ---------------------------------------------------------
        # Retryable failure means node is ready to rerun.
        # ---------------------------------------------------------

        elif state["status"] == "retryable_failed":

            action = "rerun"
            reason = "RETRYABLE_FAILURE"

            triggering = []

            terminal[node] = False
            pending[node] = False

        # ---------------------------------------------------------
        # No cache and no current attempt.
        # ---------------------------------------------------------

        else:

            action = "rerun"
            reason = "CACHE_MISS"

            triggering = []

            terminal[node] = False
            pending[node] = False

        result_nodes.append(
            {
                "node": node,
                "action": action,
                "reasonCodes": [reason],
                "dependencyDigests": context[
                    "dependencyDigests"
                ],
                "triggeringEventIds": triggering,
            }
        )

    return {
        "revision": sess["revision"],
        "acceptedEventIds": accepted_ids,
        "ignoredEventIds": ignored_ids,
        "nodes": result_nodes,
    }


# ---------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------

@app.post("/pipeline")
async def pipeline(request: Request):

    # Read raw JSON ourselves.
    #
    # This prevents FastAPI/Pydantic from producing an automatic 422.
    try:
        body = await request.json()
    except Exception:
        return error_response("INVALID_REQUEST")

    # -------------------------------------------------------------
    # Request validation.
    # -------------------------------------------------------------

    if not valid_request_shape(body):
        return error_response("INVALID_REQUEST")

    session = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    # -------------------------------------------------------------
    # Structural event validation.
    #
    # A malformed event means INVALID_EVENT.
    # Semantically invalid events are ignored later.
    # -------------------------------------------------------------

    for event in events:
        if not valid_event_structure(event):
            return error_response("INVALID_EVENT")

    # -------------------------------------------------------------
    # Session-serialized mutation.
    # -------------------------------------------------------------

    with LOCK:

        sess = SESSIONS.get(session)

        # ---------------------------------------------------------
        # First request for session.
        # ---------------------------------------------------------

        if sess is None:

            sess = new_session(
                revision,
                inputs,
            )

            SESSIONS[session] = sess

        # ---------------------------------------------------------
        # Same revision.
        # ---------------------------------------------------------

        elif revision == sess["revision"]:

            new_fingerprint = compact_json(inputs)

            # Includes all extra metadata.
            if (
                new_fingerprint
                != sess["inputFingerprint"]
            ):
                return error_response(
                    "REVISION_CONFLICT"
                )

        # ---------------------------------------------------------
        # Newer revision.
        # ---------------------------------------------------------

        elif revision > sess["revision"]:

            new_fingerprint = compact_json(inputs)

            # Preserve immutable successful cache.
            old_cache = sess["cache"]

            sess["revision"] = revision
            sess["inputs"] = copy.deepcopy(inputs)
            sess["inputFingerprint"] = new_fingerprint

            # Clear all current attempt/terminal state.
            sess["states"] = fresh_node_states()

            # Event IDs belong to the session globally, but old
            # revision events are not replayed into the new revision.
            #
            # Keep the global event identity table so an accepted
            # event ID cannot later be rebound.
            sess["cache"] = old_cache

        # ---------------------------------------------------------
        # Older revision.
        # ---------------------------------------------------------

        else:
            # Inputs/events from an older revision must not alter
            # current state. We still return current readback.
            return build_response(
                sess,
                [],
                [
                    event["eventId"]
                    for event in events
                    if (
                        isinstance(event, dict)
                        and "eventId" in event
                        and isinstance(
                            event["eventId"],
                            str,
                        )
                    )
                ],
            )

        # ---------------------------------------------------------
        # Atomic event batch.
        # ---------------------------------------------------------

        snapshot = copy.deepcopy(sess)

        accepted_ids = []
        ignored_ids = []

        for event in events:

            result = process_event(
                sess,
                event,
            )

            if result == "accepted":

                accepted_ids.append(
                    event["eventId"]
                )

            elif result == "ignored":

                ignored_ids.append(
                    event["eventId"]
                )

            elif result in {
                "EVENT_ID_CONFLICT",
                "EVIDENCE_CONFLICT",
                "STATUS_CONFLICT",
            }:

                # Roll back the entire batch.
                SESSIONS[session] = snapshot

                return error_response(result)

        return build_response(
            sess,
            accepted_ids,
            ignored_ids,
        )


@app.get("/healthz")
def healthz():
    return {"ok": True}
