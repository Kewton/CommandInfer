# Zero-trust batch queue: design (Phase 0)

This document fixes the data and policy contracts that every later phase of the zero-trust batch
inference and job-control platform builds on. It needs no uncommitted note or external
repository. Phase 0 delivers design and contracts only. Every section marks what is implemented.

## 1. Scope and phase map

| Phase | Delivers | Status in this Issue |
| --- | --- | --- |
| 0 | This design, the SQLite DDL, `result.json` v1.0, `classify_stop_reason`, the Selective Retry table, the `AgentAdapter` protocol | Implemented as contracts |
| 1 | QueueStore CRUD, leases, CLI subcommands, migrations | Planned |
| 2 | JobRunner for local execution and attempt bookkeeping | Planned |
| 3 | `jobqueue/retry_policy.py` wiring Selective Retry into queue transitions and a circuit breaker | Planned |
| 4 | Docker multi-layer isolation and the independent Verify runner | Planned |
| 5 | SWE-bench zero-leakage integration | Import and export implemented (10.1) |
| 6-7 | k8s/k3s runners and resource recovery | Planned |
| 8 | PostgreSQL distributed QueueStore | Planned |

The invariants that never change across phases:

- A managed resource is terminated on every exit path, including errors and interrupts, and
  termination is confirmed before a run is recorded as done.
- A worker self-report never overwrites a measured fact.
- A network destination outside the local machine is used only when the job's data policy and the
  administrator registry both allow it.
- Evaluation stays zero-leakage: no gold patch, gold test or upstream fix reaches a prompt, a model
  or a selection step.

## 2. Architecture and responsibility boundaries

- **Controller.** Accepts CLI and API requests, validates a job against the destination policy,
  persists it, and reports state. It owns no long-running work.
- **QueueStore.** The only component that reads and writes the database. It enforces cross-row and
  cross-table conditions inside one transaction, plus lease expiry and state-transition order.
- **Provider.** Abstracts a compute backend: provision, inspect ownership, terminate. The RunPod
  provider is one implementation. A provider never stores a raw credential in the database.
- **Proxy.** The only network path an agent may use. It enforces an endpoint allowlist, refuses
  redirects, redacts credentials, and records request counts. A job that requires isolation may
  talk only through it.
- **JobRunner.** Owns one attempt end to end: build the invocation through an adapter, start the
  process or container, measure the outcome, quarantine the patch, run the independent Verify,
  assemble `result.json`, and hand the attempt back to the QueueStore.
- **AgentAdapter.** Translates a job request into a harness-specific invocation and normalizes a
  self-report plus measurements into the shared result.

The dependency direction is one way: the package under `src/commandinfer/` never imports the
scripts under `scripts/`, and the distributed wheel stays free of the evaluation tooling.

## 3. SQLite schema

The authoritative DDL is [schema.py](../src/commandinfer/jobqueue/schema.py). This section explains
the intent and the guarantees; the full statement text lives in the module so it cannot drift from
the tests. There are four tables: `schema_meta`, `drain_runs`, `jobs` and `job_attempts`.

### 3.1 schema_meta

`schema_meta` stores `('schema_version', '1')`. The key is non-null and non-blank, the version is a
string, and initialization checks it before doing anything else. The table is created with the rest
and never migrated in place.

### 3.2 jobs

A job is one unit of work. The row records what to run, where, under which policy, and what
happened.

- **status**: `queued`, `running`, `retry_pending`, `verified_ready`, `review_ready`, `failed`,
  `applied`, `cancelled`.
- **data_policy**: `local_only` (default), `approved_endpoints`, `cloud_allowed`. See section 4.
- **target_mode**: `repo`, `image` or `container`. The matching target column is mandatory:
  `repo_path`, `docker_image` or `target_container`.
- **isolation_policy**: `strict` (default) or `proxy_only`. `proxy_only` requires `target_mode =
  'container'` and `data_policy = 'cloud_allowed'`; every other combination is rejected.
- **prompt, verify_cmd, allow_empty_patch, agent_harness** and the agent binary/configuration
  columns describe the attempt template.
- **current_drain_id** is a foreign key to `drain_runs`. It is set exactly when `status =
  'running'`.
- **attempt_count, max_attempts, max_iterations, timeout_seconds, priority** bound the work.
  `max_attempts` defaults to 2, so the first selective retry is possible.
- **result_json, result_path, patch_path, patch_sha256, patch_bytes, applied_commit, applied_at**
  record the artifact, its reference paths and its application.
- `retry_meta_prompt` carries the suffix meta instruction the runner appended on a retry, and
  `last_error` keeps the last failure text.

The state machine is:

```text
queued ──> running ──> verified_ready ──> applied
                   ├─> review_ready ──> applied
                   ├─> failed
                   └─> retry_pending ──> running
queued/review_ready/failed ──> cancelled
```

`verified_ready` is the only state that asserts a clean independent Verify. Its row CHECK requires
`verify_cmd` and `base_sha` present and non-blank. An unverified candidate, including a non-editing
report allowed by `allow_empty_patch = 1`, stops at `review_ready`; `allow_empty_patch` never
weakens the promotion condition.

The per-attempt checks that need another row or a timestamp ordering are not row CHECKs. The
QueueStore performs them in the same completion transaction: state-transition order, the "same
drain, latest attempt" rule, agreement with the destination registry, date formats and ordering,
and the absence of raw credentials.

### 3.3 drain_runs

A drain is one bounded run of the queue, usually tied to a managed resource. Batch result status
and resource recovery are deliberately separate, because a run can end while a resource still needs
to be reclaimed.

- **status**: `running`, `completed`, `stopped`, `interrupted`, `failed`.
- **resource_status**: `none`, `provisioning`, `active`, `terminating`, `terminated`,
  `cleanup_failed`.
- **ownership_ref** and **provider_instance_id** identify the resource. Raw credentials never go
  here.
- **termination_confirmed_at** is set exactly when `resource_status = 'terminated'`, in both
  directions: a terminated resource must carry the confirmation, and a confirmation may not appear
  on a resource that is not terminated.
- **cleanup_error** is non-blank, for the operator, when `resource_status = 'cleanup_failed'`.
- **billing_start_at, hourly_rate_usd, budget_usd, max_runtime_seconds, idle_timeout_seconds,
  max_consecutive_errors, fixed_cost_usd, deadline_at, total_cost_usd, stop_reason** record the
  cost envelope and the result. The idle timeout and the consecutive-error stop keep their existing
  safety meaning.
- **provider_name, provider_billing, termination_grace_seconds, summary_json** keep the provider
  detail and the batch summary.

A resource that is not yet confirmed terminated is never silently forgotten. Except for
`resource_status = 'none'`, a row must carry `ownership_ref` or `provider_instance_id`, so a later
run can find it and reclaim it. `resource_status = 'none'` must not carry a `provider_instance_id`,
so a row cannot claim a resource it does not have.

The recovery state machine is:

```text
none ──> provisioning ──> active ──> terminating ──> terminated
                                     └─> cleanup_failed ──> terminating
```

A `cleanup_failed` state blocks new launches that would depend on the same ownership scope until
the resource is confirmed terminated. The QueueStore, not the row CHECK, enforces that launch gate.

### 3.4 job_attempts

An attempt is one execution of a job. It is immutable history for the things that were measured.

- **job_id** and **attempt_no** form a unique pair. `UNIQUE (job_id, attempt_no)` rejects a
  duplicate attempt number.
- **drain_id** and **job_id** are foreign keys with `ON DELETE RESTRICT`. `drain_runs` references
  no other table, so there is no cycle.
- **status**: `running`, `succeeded`, `failed`, `timed_out`, `interrupted`, `aborted`.
- **agent_harness, model_name** snapshot what ran. **data_policy, destination_ids_json** snapshot
  the policy decision.
- **base_sha, image_digest** snapshot the input.
- **container_owned** records whether this attempt must reclaim a container.
- **isolation_level**: `strict` or `proxy_only`.
- **proxy_token_id** is an identifier, never a raw token.
- **patch_safety_passed, patch_sha256, patch_bytes** describe the quarantined patch.
  **result_path** and **patch_path** are the references to the stored result and diff.
- **prompt_tokens, completion_tokens** record usage. The audit counters **allowed_requests,
  rejected_403, rejected_redirect, upstream_timeout, upstream_error, client_disconnect,
  kev_requests, bytes_in, bytes_out** use the same names as the proxy counters in Issue #52. Every
  usage and counter column is a non-negative integer, and NULL means it is not finalized.
- **verify_executed, verify_passed, verify_exit_code** describe the independent Verify.
  `verify_executed` is an explicit boolean or NULL: false means it did not run, NULL means the
  history is unknown. When it did not run, both the pass flag and the exit code are NULL; when it
  passed, the exit code is 0.
- **inference_requests** counts inference POSTs that received an upstream 2xx for this attempt.
  NULL means the final statistics are not finalized; it is distinct from a confirmed zero. Transfer
  attempts are counted separately.
- **stop_reason, stop_class, exit_code, retry_reason** describe how the attempt ended.
  `retry_reason` is NULL, `empty_patch` or `unverified_turn_limit`.
- **runner_metadata_json** is a JSON object for runner-specific recovery data.
- **lease_expires_at** is reserved for the future distributed lease and may be NULL.

A `running` attempt carries no `finished_at`; every non-running attempt carries one. The row CHECKs
also reject a pass flag without an executed Verify and a passed Verify with a non-zero exit code.

### 3.5 Row CHECKs and QueueStore checks

The database enforces what a single row can prove:

- enumerated values for status, policy, target mode, isolation, binary mode, configuration mode,
  retry reason and stop class;
- non-blank strings, with NULL allowed only where the column is optional, and with tabs and
  newlines rejected as well as spaces;
- numeric columns checked with `typeof`, so text cannot be stored in an INTEGER or REAL column;
- JSON shape (array or object) for every JSON column;
- the `running` equivalence for `current_drain_id` and `finished_at`;
- the target-mode column requirement;
- the `proxy_only` combination rule;
- the `verified_ready` requirement for `verify_cmd` and `base_sha`;
- the `approved_endpoints` requirement for a non-empty destination array and a policy version;
- the resource-status, confirmation, ownership and cleanup-error rules;
- the uniqueness of `(job_id, attempt_no)`;
- the Verify consistency rules, written with NULL-safe comparisons so a passed Verify must carry an
  exit code of 0 and a non-NULL exit code.

The QueueStore enforces what a single row cannot:

- references to other tables or rows and the completion that adopts only the running drain and the
  latest attempt;
- the order of state transitions;
- agreement with the administrator destination registry;
- date formats and timestamp ordering;
- the absence of raw credentials and other secret patterns;
- the launch gate while a resource is `cleanup_failed`;
- that the independent Verify used the same base revision and image as the attempt.

### 3.6 Initialization and connection settings

Initialization is atomic and safe under concurrency, in this order:

1. Refuse a call made inside an open transaction.
2. Set `busy_timeout = 5000`.
3. Take `BEGIN IMMEDIATE` and, in that one transaction, check the database,
   create the four tables if none exist and insert `schema_version = 1`.
4. `COMMIT`; a failure runs `ROLLBACK`, so no table remains and no transaction
   stays open, including on an `autocommit=True` connection.
5. Only after accepting or creating the database, enable WAL (retrying while
   another process holds it) and set `synchronous = FULL` and
   `foreign_keys = ON`, each verified.

Two concurrent first initializers serialize. A foreign, partial or wrong-version database is
refused and keeps its journal mode and content; nothing is migrated or dropped, and `:memory:`
reports `memory` for WAL.

## 4. Destination data policy (Planned)

Every outbound destination is classified, and the classification is recorded on the job and
snapshotted on the attempt.

- **local_only** is the default. Inference stays on the local machine or a local model endpoint. No
  remote provider receives the prompt or the repository.
- **approved_endpoints** allows only destinations named in the administrator registry. The job must
  carry a non-empty `approved_destination_ids_json` array and a non-blank
  `destination_policy_version`. A row that claims this policy without both is rejected by the
  database.
- **cloud_allowed** allows a remote endpoint chosen by the run, but still records the destination
  ids on the attempt so an audit can reconstruct where data went.

The registry is a file named `destinations.yaml`, maintained by the administrator, not by a worker.
Each entry has an id, a provider, an endpoint, a policy version and who approved it. The file is
validated against the job's `destination_policy_version` in the same transaction that moves a job
to `running`. Secrets are referenced by environment or secret name, never written into the registry
or the queue. A raw key must not appear in any queue column.

### 4.1 Concurrency per destination and model (Implemented)

`concurrency.yaml` in `$COMMANDINFER_CONFIG_DIR` (default `~/.config/commandinfer`) says how many
attempts `queue drain` runs at once for each destination and model. It is not part of
`destinations.yaml`, where an edit changes the approval version and invalidates approved jobs.

```yaml
version: 1                    # required; everything else is optional
docker_concurrency: 10        # cap on attempt containers
destinations:                 # fixed destinations: ids from destinations.yaml
  mac-studio:
    default: 2
    models: {qwen4: 3}
providers:                    # destinations whose URL changes at every launch
  runpod:
    default: 4
    models: {qwen4: 8}
    gpus:
      "RTX PRO 6000 Blackwell": {models: {qwen4: 10}}   # may also have a default
```

- **Lookup.** The first match wins: `destinations.<id>`, then `providers.<name>.gpus.<gpu>`, then
  `providers.<name>`; in each, `models` before `default`. A model is matched by config name
  (`--config`, or the file name without its suffix for a YAML path), then by `served_model_name`.
  RunPod GPU names are normalized as in `rates.yaml`. Without `--destination-id`, every inference
  destination registered for the endpoint URL is looked up and the smallest value is used. The
  lookup is a pure function, so it can be repeated when an instance starts on another GPU; the
  `endpoint` provider has no GPU type.
- **Precedence.** Attempts: `--concurrency`, then the lookup, then 1. Container cap:
  `--docker-concurrency`, then `docker_concurrency`, then none. The smaller of the two is used.
- **Warnings** (stderr; the drain goes on). `--concurrency` is higher than the lookup, the attempts
  times the container memory limit, or (#144) the largest Harbor tasks (each max(main + services,
  verifier)), need more than Docker's memory. A memory value that cannot be read is ignored.
- **Errors.** Bad syntax, a repeated or unknown key, or a limit that is not an integer of 1 or more
  ends the drain with exit code 2 before it starts a provider or claims a job. Without the file,
  only the options apply.
- **Record.** `summary.json` of the drain has `concurrency` and `concurrency_source`:
  `--concurrency`, `--docker-concurrency`, `default`, or a key such as `concurrency.yaml:
  destinations.mac-studio.models.qwen4`.

## 5. Billing safety (Planned)

Billing safety is a set of guarantees, not a best effort. A change that touches them must name the
tests that prove they still hold. Issue #110 adds Selective Retry, the command provider, `/metrics`.

### 5.1 `queue drain --provider runpod` (Implemented)

The code is [provider_session.py](../src/commandinfer/jobqueue/provider_session.py), the tests are
[test_drain_providers.py](../tests/test_drain_providers.py).

- **Before the launch.** Nothing is started when an earlier drain left an instance that is not
  confirmed terminated (exit 1), a limit or a rate is unusable (exit 2), no job may go to a `runpod`
  destination (exit 0), or the provider account cannot be identified (exit 1).
- **Limits.** `--max-runtime` (default 3600 s) counts from just before the create request until the
  pod must be gone, and includes `--termination-grace-seconds` (default 120, at least 60).
  `--max-budget-usd` becomes time, `(budget - --fixed-cost-usd) / rate`; the shorter time applies.
  The rate of every candidate GPU must be known and the highest one is used. A higher real rate
  shortens the deadline; nothing extends it. For a provider that is not billed, such as `endpoint`,
  budget and fixed cost only cause a warning; the other options of this group exit with 2.
- **Intent, then ID.** The `provisioning` row with `ownership_ref`, limits, deadline and account ID
  is committed before the create request. The returned ID starts the watchdog and is committed with
  `active`, then added to `instances.json` beside the database, which is the authority. An error in
  between terminates the pod by the ID in memory.
- **Lost response.** The create request is never sent again. After up to three lookups a pod is
  terminated only when it alone matches `ownership_ref`; otherwise the row is `cleanup_failed`.
- **Destination.** The pod's URL, ID, port and addresses must match every chosen destination, or the
  pod is terminated and no job is claimed. The key goes only to these addresses, also in
  health checks, which follow no proxy of the environment and no redirect.
- **Reasons to stop.** The earliest stops new claims: the deadline minus the grace, `--idle-timeout`
  (ready, but no attempt runs), `--max-consecutive-errors` (default 5, counting attempts to be tried
  again), three failed health checks in a row, SIGINT, SIGTERM or an exception. Elapsed time is the
  larger of the monotonic and the UTC difference, because the machine may sleep.
- **Termination.** Attempts are told to stop, then the pod is terminated and confirmed gone, and only
  then does the drain wait for Docker, workers and the proxy. Both calls are repeated in the time
  that is left, and Ctrl-C does not cut them. A watchdog thread that touches neither Docker, SQLite
  nor files does it when the main thread has not begun after a quarter of the grace.
- **Result.** Unconfirmed: `cleanup_failed`, the pod is named, exit 1 even after Ctrl-C, and the next
  billed drain is refused. Confirmed: exit 1 for a limit or an error, 130 for SIGINT, 143 for
  SIGTERM. `provider` in `summary.json` has the state, times, rate and its source, and the cost.
  An attempt interrupted by SIGTERM stays `failed` and is not retried automatically. The non-billed `endpoint` drain handles SIGTERM too: it stops claiming, records interrupted attempts, cleans attempts, proxy and network and exits 143; Ctrl-C stays 130 and marks the interrupted attempt failed (10.2).
- **Not covered.** While the process is killed, the machine sleeps or is off, or RunPod cannot be
  reached, nothing here can stop the billing. The next drain on the same database, and only on that
  one, detects the row and refuses to launch, but the pod bills until it is collected (5.2).

### 5.2 Collecting a pod that an earlier drain left (Implemented)

A killed drain, or an unconfirmed termination, leaves an open row and maybe a pod that still bills.

1. **Check.** `commandinfer queue status --db <db> --json` shows `provider_instance_id`,
   `ownership_ref` and `cleanup_error` of each drain. In the RunPod console of the account that
   started it, look for that pod ID or, without an ID, for a pod named like the `ownership_ref`.
2. **Collect.** With `RUNPOD_API_KEY` of that account, run `commandinfer queue drain --db <db>
   --provider runpod --reconcile-terminate-orphans`. Then the drain works as usual: **a job for the
   cloud in the queue starts a new pod.** Without the option an old pod gets no request.
3. **Still open** (exit 1 with the reason). Terminate the pod in the console or with
   `commandinfer down --provider runpod <pod ID>`, then repeat step 2 to close the row with proof.

A row passes `terminating` and becomes `terminated` only with the proof below, tested in
[test_queue_reconcile.py](../tests/test_queue_reconcile.py); else it is `cleanup_failed`.

- **Account.** Nothing is terminated or believed unless the key belongs to the recorded account:
  another one answers "not found" for a pod that bills. A row of another provider stays open.
- **Known ID.** The pod is terminated and confirmed gone by its ID; an empty list is no proof.
- **Unknown ID.** One exact match of `ownership_ref`: its ID is committed, then as above. Several:
  nothing is terminated. None: closed only when the create request is at least 120 seconds old and
  REST and GraphQL both answered without an error or a further page.
- **instances.json.** A billed drain removes an entry whose drain is `terminated` in the database
  if pod ID, `drain_id` and `ownership_ref` match.

## 6. result.json v1.0

The contract implementation is [agent_result.py](../src/commandinfer/contracts/agent_result.py).
The runner assembles the document; the agent only writes a self-report. It looks like this:

```json
{
  "schema_version": "1.0",
  "stop_reason": "completed",
  "stop_class": "completed",
  "summary": "short human summary",
  "notes": ["optional note"],
  "trusted": {
    "exit_code": 0,
    "patch_extracted": true, "patch_bytes": 42, "patch_sha256": "...",
    "verify_executed": true, "verify_passed": true, "verify_exit_code": 0,
    "verify_start_failed": false,
    "security_passed": true, "security_violations": [],
    "inference_requests": 7, "agent_executed_after_last_edit": true,
    "interrupted": false, "deadline_exceeded": false, "config_error": false,
    "oom": false
  }
}
```

Trust rules:

- The self-report and the measurements are different types. The assembler copies `exit_code`, the
  patch data, the independent Verify result, `security` and `inference_requests` from the
  measurements only.
- A self-reported key with a trusted name is discarded. If the worker writes `exit_code: 99`, the
  assembled document still carries the measured value.
- `stop_class` is recomputed from `stop_reason` with the shared `classify_stop_reason`. A file that
  carries a different class is rejected on parse.
- Only the string `"1.0"` is accepted as the version. A number, or any other string, is rejected.
- Unknown keys in the trusted part (and at the top level) are rejected on parse, so a file cannot
  smuggle in a field the contract does not define.
- `verify_executed` and `agent_executed_after_last_edit` are a boolean or NULL, never `0`/`1`;
  false and NULL are different facts.
- A `security_passed` of true cannot carry a non-empty `security_violations`.
- The document is limited to 1 MiB, a self-report summary to 64 KiB, notes to 100 items and 64 KiB
  in total, and `stop_reason` to 1024 UTF-8 bytes. `NaN` and `Infinity` are rejected on read and on
  write.

`classify_stop_reason`, `STOP_CLASSES` and `NORMAL_STOP_CLASSES` live in the contract module.
[swebench_analyze.py](../scripts/swebench_analyze.py) imports them and re-exports the same names,
so the existing classification, including `no_stop_event` and `hidden_path`, is preserved byte for
byte. The analysis behaviour is unchanged.

## 7. Selective Retry decision table

The retry decision is a pure function of the assembled result, the job's `allow_empty_patch`
setting, the attempt count, the attempt limit and whether a `verify_cmd` was configured. A blank
`verify_cmd` is treated as absent. The rows below are evaluated top to bottom; the first match
decides.

Anomalies fail with no retry and come from measured values only: a safety violation, a diff
extraction error, a deadline, an interrupt, a configuration error, an OOM, an exit code other than
0 or 1. `stop_class` is self-reported, so it is used only to forbid a retry on `wall_clock` and to
require `budget` for the `unverified_turn_limit` retry.

| Condition | Target status | Retry |
| --- | --- | --- |
| Safety violation, extraction error, deadline, interrupt, config error, OOM | failed | no |
| Exit code other than 0 or 1 | failed | no |
| Independent Verify could not start | failed | no |
| Independent Verify executed and failed | failed | no |
| Verify passed, empty patch, `allow_empty_patch = 1`, exit 0, at least one inference success | review_ready | no |
| Verify passed, empty patch, otherwise | failed | no |
| Verify passed, `inference_requests = 0` | failed | no |
| Verify passed, agent exit 0, non-empty patch with hash and safety, non-blank `verify_cmd`, Verify exit 0 | verified_ready | no |
| Verify passed, otherwise (for example agent exit 1) | review_ready | no |
| Empty patch, `allow_empty_patch = 1`, exit 0, at least one inference success | review_ready | no |
| Empty patch, `allow_empty_patch = 1`, anything else | failed | no |
| Empty patch, `inference_requests` is 0 or NULL | failed | no |
| Empty patch, attempt limit reached | failed | no |
| Empty patch, `wall_clock` stop | failed | no |
| Empty patch, extraction ok, `inference_requests > 0`, attempts remain | retry_pending (`empty_patch`) | yes |
| Non-empty patch, `inference_requests = 0` | failed | no |
| Non-empty patch, no `verify_cmd`, statistics unfinalized (`NULL`) | review_ready | no |
| Non-empty patch, no `verify_cmd`, agent history unknown | review_ready | no |
| Non-empty patch, no `verify_cmd`, attempt limit reached | review_ready | no |
| Non-empty patch, no `verify_cmd`, `verify_executed = false`, agent did not run after the last edit, stop class budget, `inference_requests > 0` | retry_pending (`unverified_turn_limit`) | yes |
| Non-empty patch, `verify_cmd` declared but Verify did not execute | review_ready | no |
| Non-empty patch, no `verify_cmd`, otherwise | review_ready | no |

Only `empty_patch` and `unverified_turn_limit` return a retry. Each returns a suffix meta
instruction that is appended to the next prompt: the first asks for the smallest correct edit and a
test run, the second asks for the verification command to be run after the last edit. An explicit
zero or an unknown inference count never retries, so a retry cannot loop on a broken upstream. The
QueueStore, not this decision, checks that the independent Verify used the same base revision and
image as the attempt.

## 8. Docker multi-layer isolation (Planned)

Docker isolation is layered so that one failed layer does not silently expose the network.

- **Per-attempt internal network.** Each attempt gets its own Docker network created with
  `--internal`. There is no default route from the task container to the outside.
- **Gateway precheck.** Before the task starts, the runner checks that the network's IPv4 gateway
  mode is `isolated` (`gateway_mode_ipv4 = isolated`). If the check fails, the attempt fails closed
  and does not start.
- **Proxy-only egress.** The task container may reach only the proxy sidecar on that network. The
  proxy enforces an endpoint allowlist, refuses redirects, injects the real credential itself, and
  logs request counts. The task never holds the real credential.
- **Patch quarantine.** The diff the agent produced is extracted and inspected before Verify. A
  patch that fails the safety inspection is not applied. The patch hash and byte count are recorded
  on the attempt.
- **Independent Verify.** Verify runs in a separate container with `--network none`, on the same
  base revision and image, so it cannot reach the network and cannot see the agent's runtime state.
  A Verify that cannot start is a failure, not a pass.

The isolation audit reads proxy refusals and upstream errors as evidence; a command exit status of
0 is never proof of a connection.

## 9. Multi-harness AgentAdapter

The protocol is in [base.py](../src/commandinfer/adapters/base.py) and depends only on the standard
library and the local contract types.

```text
invocation = adapter.build_invocation(request)
result     = adapter.normalize_result(report, measured=measurements)
```

- `build_invocation` returns an argument array, extra environment variables and any configuration
  files the runner must materialize. It never returns a shell string.
- `normalize_result` takes the agent's self-report and the measurements separately and calls the
  shared assembler, so the adapter cannot move a reported value into the measured, trusted part.
- `harness_name` identifies the harness for the attempt snapshot.

## 10. SWE-bench zero-leakage integration (Planned)

The evaluation pipeline stays zero-leakage. The queue and the runner may carry a task identifier,
the base revision and the problem statement, but never a gold patch, a gold test or an upstream
fix. The selection stages read candidate patches and repository files only. Nobody working on an
Issue looks up upstream fixes, gold data or the history of an evaluated repository.

### 10.1 `queue import-swebench` and `queue export-swebench` (Implemented)

The import reads five dataset fields and drops the rest while parsing. The export writes patches
that match their record and pass a new inspection. The rules are in section 6 of the
[evaluation guide](swebench-evaluation.md), the [tests](../tests/test_queue_swebench.py) check them.

### 10.2 HarborRunner: Harbor tasks such as Terminal-Bench (Implemented)

One `container` attempt is one trial of an external Harbor. The agent runs `isolated`, with the proxy as its only network; `tests/` arrive after it is stopped and its token revoked, `solution/` never. A Terminal-Bench 4.1 job records the image IDs of its Compose services and its verifier: they start in the internal network, unlisted Compose settings are refused, and the verifier grades in its own container.
[Code](../src/commandinfer/runners/harbor.py), [tests](../tests/test_harbor_runner.py), [4.1 tests](../tests/test_harbor.py), [drain tests](../tests/test_queue_harbor.py), [Docker E2E](../tests/test_queue_harbor_e2e.py). Before the launch, the drain checks task, Harbor, local images and agent, and ends with exit code 2 if one does not fit; a job added later waits with a warning.
A graded wrong answer resets `--max-consecutive-errors`; a failed agent, pod or proxy counts; a mere timeout changes nothing. After a kill, the next drain cleans up by the attempt's and proxy's labels. Every drain, including one with only `repo` and `image` jobs, marks its inference proxy and package relay with `commandinfer.batch_id=queue-...`, derived from the database path and inode (identity); a copied database gets another mark. Before starting its own proxy, the next drain that actually runs a Docker-using job removes only old proxies and networks with its own mark; a drain that runs no job leaves them. A `container` job stops when removal is unconfirmed (`OLD_PROXY_LEFT`), while a `repo`/`image` drain warns and continues. A SIGTERM to an `endpoint` drain stops new claims, records each interrupted attempt as `interrupted`, returns the job to `retry_pending` when attempts remain, cleanup is confirmed and `--reconcile-policy` is `requeue` (otherwise `failed`), cleans its attempts, proxy and network and exits 143; the drain row and `summary.json` are `interrupted` with `stop_reason=sigterm`. Ctrl-C still exits 130 and keeps the interrupted attempt `failed`. A SIGKILL or power loss during shutdown can still leave resources; the next drain that actually runs a job on the same database recovers the marked proxies, while proxies left by versions without the mark are checked and removed by hand.
Only `queue prepare-terminal-bench` (#144, [tests](../tests/test_prepare_terminal_bench.py)) builds or pulls 4.1 images: under names of task, commit and role, outside images by digest, never rebuilt or removed; `tests/` only as the verifier's build context.

**Package registries (#147, opt-in; [guide](terminal-bench-evaluation.md), [tests](../tests/test_queue_package_proxy.py)).** With `harbor.agent_network` = `{"policy": "package-registries", "list_version": 1}` and the tag that says the same, the agent also reaches [the relay](../src/commandinfer/package_proxy.py) of #146: `GET`/`HEAD` to the Debian, Ubuntu and PyPI hosts of a versioned list, no `CONNECT`. Only container jobs with `cloud_allowed` and without `--offline` may say so; add, import and every runner check it. `isolated` is then false, the attempt keeps the counts and the request list, and one run never has two conditions.
- *Separation.* The relay has no provider key, endpoint key or token and knows an attempt by its source address. It has the image and hardening of the inference proxy. A drain starts it only for a job that is a candidate at the start; a later job waits for the next drain.
- *Order.* Join both proxies, register the address, wait for the confirmation, start the agent; stop it, revoke, wait until no connection is left, take both proxies out, check that only the task's containers are in the network, grade. What is not confirmed is not graded. An address may be reused, so every way out revokes before the containers go, and a network whose address is not confirmed as revoked is kept until the relay has stopped.
- *Billing and kills.* The pod ends first, then the inference proxy, then the relay, each also after a failure or Ctrl-C in the step before. The next drain removes both proxies before it reclaims attempts; if one is left, it still collects the pod of the earlier drain and then starts no task.

## 11. AttachedContainerRunner: strict and proxy_only (Planned)

An attached container is a target the queue does not create. Its runner has two policies.

- **strict** is the default. The attached container is placed on the per-attempt internal network.
  It still reaches a destination that `data_policy` allows, but only through the audited proxy; the
  runner adds no other egress path.
- **proxy_only** is allowed only for a container target with `data_policy = 'cloud_allowed'`. The
  agent is routed through the audited proxy and the runner adds no direct egress path, but
  `proxy_only` cannot guarantee that the existing container has none. The row CHECK rejects every
  other combination.

Both policies snapshot `isolation_level` on the attempt, so an audit can tell which policy ran.

## 12. Extension plan (Planned)

The contracts are shaped so later backends do not change the queue semantics.

### 12.1 k8s/k3s (Phase 6-7)

A Kubernetes runner maps `drain_runs.resource_status` to the lifecycle of a Job or Pod:
`provisioning` while it is being created, `active` while it runs, `terminating` during deletion, and
`terminated`, with `termination_confirmed_at`, only after the API confirms deletion. Ownership is
recorded through a namespace and label reference. `cleanup_failed` keeps the row and blocks a new
launch in the same scope.

### 12.2 PostgreSQL distributed QueueStore (Phase 8)

A distributed QueueStore keeps the same logical schema, with the row CHECKs translated to table
constraints and the cross-row rules from section 3.5 moved into the same transaction. The interface,
the `result.json` contract and the Selective Retry table do not change. It is opt-in, SQLite stays
the default for a single machine, and the reserved `lease_expires_at` column covers its leases.

## 13. What is implemented now and what is planned

Phase 0 implemented the DDL in [schema.py](../src/commandinfer/jobqueue/schema.py) and the
contracts of sections 6, 7 and 9. Headings mark later additions; section 1 lists what is planned.
The [team harness](dev/team-harness.md) has the roles and the sensitive scope (cost safety,
evaluation integrity). No worker starts a pod, sends to a paid provider or runs a real evaluation.