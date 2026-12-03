# Operating cad-ingest

## Processes

One image, three components:

| Component | Start | What it does |
|---|---|---|
| `api` | default `CMD` (`uvicorn app.main:app`, port 8080) | HTTP API. Stateless: all state is in Redis, any number of replicas |
| `worker` | `docker run <image> worker` (command `worker`, i.e. `python -m app.worker`) | an RQ worker pool: `MAX_CONCURRENT_CONVERSIONS` workers plus `INSPECT_WORKERS` for questions about 3D models, each forks one work-horse per job |
| Redis | `REDIS_URL` | queues and job state; any Redis 6 or later. A shared Redis is fine with a database index of its own, e.g. `redis://redis:6379/3` |

Health checks:

```bash
curl -f http://localhost:8080/health          # api
worker check                                  # worker: exit 0 if a worker of this host is registered in Redis
```

A complete setup is in [`docker-compose.yml`](../docker-compose.yml).

Queues: `cad-interactive` is served before `cad-bulk` (priority `interactive` / `bulk` per job), `cad-callbacks` before
both. Jobs of the operation `inspect` go to `cad-inspect`, whatever their priority: someone waits for the answer, so
`INSPECT_WORKERS` workers take only these, and the other workers take them first when they are free. All four live in
the Redis database of `REDIS_URL`.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis (api and worker) |
| `API_TOKEN` | not set | if set, `/jobs` requires `Authorization: Bearer <token>` (api) |
| `MAX_CONCURRENT_CONVERSIONS` | `2` | RQ workers per `worker` container, i.e. conversions in parallel (worker) |
| `INSPECT_WORKERS` | `1` | further RQ workers per `worker` container that take only `inspect` jobs, so a question about a model is answered while all conversions are busy; `0` for none. Each runs its jobs under the same limits as a conversion, so the container's memory is shared by up to `MAX_CONCURRENT_CONVERSIONS` + `INSPECT_WORKERS` jobs (worker) |
| `CONVERSION_TIMEOUT_SECONDS` | `600` | hard limit per attempt (download, conversion and upload), RQ kills the work-horse |
| `MAX_FILE_SIZE_BYTES` | `524288000` | limit for the source (500 MB), enforced while streaming |
| `MEMORY_LIMIT_MB` | from the container | `RLIMIT_AS` of each work-horse. Not set: 85 % of the container memory limit (cgroup v2 `memory.max`, v1 `memory.limit_in_bytes`); without a container limit `8192`. It is not divided by `MAX_CONCURRENT_CONVERSIONS`, because it caps reserved address space, not real use |
| `MIN_FREE_DISK_MB` | `1024` | free space in the temp dir that must remain; below it a job is not failed but queued again later |
| `MAX_QUEUED_JOBS` | `10000` | waiting jobs (both priorities) before `POST /jobs` answers `503` (api) |
| `MAX_ATTEMPTS` | `3` | runs per job for failures that are not the file's fault, first run included |
| `RESULT_TTL_SECONDS` | `86400` | how long a finished job (markdown, error) can be read |
| `MAX_MARKDOWN_CHARS` | `2000000` | the markdown is truncated beyond this (with a warning) |
| `RETRY_DELAY_SECONDS` | `30` | first delay before a re-run (then x4: 30 s, 2 min) and before a callback retry (then x2) |
| `OCR_LANGUAGES` | `deu` | Tesseract languages for the texts on photos and scans: `eng` for English drawings, `deu+eng` for both (the image has `deu` and `eng`; add other `tesseract-ocr-*` packages in your own image) |
| `SYMBOL_LIBRARIES` | `/libraries` | folders (separated by `:`) with symbol libraries added to the built-in ones: library folders, ZIPs and DXF files (worker) |
| `DEFAULT_SYMBOL_LIBRARIES` | `din-10628,floor-plan,iec-60617,building-symbols` | installed libraries (comma-separated ids) used when a job names none; earlier ones win on equal block names (worker) |
| `MAX_LIBRARY_SIZE_BYTES` | `52428800` | limit for each library a job brings along in `library_urls`, and for a library to check (`check_library`) (50 MB) |
| `MODEL_CACHE_DIR` | temporary directory `/cad-ingest-models` | where the inspection models of 3D files are kept between jobs (operation `inspect`, jobs with a `cache_key`) |
| `MODEL_CACHE_MB` | `1024` | disk the inspection models may take; the least recently used are removed beyond it, `0` keeps none. An IFC model of 25 MB takes about 13 MB |
| `MAX_SCAN_PAGES` | `20` | pages of a PDF or TIFF scan converted per job at most; each takes 10 s to a few minutes, and pages that would end after 90 % of `CONVERSION_TIMEOUT_SECONDS` are left out |
| `PROFILES` | (empty) | folders with profiles of kinds of drawing added to the built-in ones, separated by `:` ([Profiles](profiles.md)) (worker) |

The environment is read when a job starts, so settings are per container: the api needs `REDIS_URL`, `API_TOKEN`,
`MAX_QUEUED_JOBS`; the worker everything else.

## Symbol libraries

A worker reads the built-in starter library and every library in `SYMBOL_LIBRARIES` when it starts, before it forks
its work-horses, and publishes the list in Redis for `GET /libraries`. A broken library, two libraries with the same id
or an unknown id in `DEFAULT_SYMBOL_LIBRARIES` stop the worker with a log message saying why, so a bad library never
reaches a running service. The log lists every library with its version and number of symbols. Give all workers the
same libraries: the last worker to start publishes the list, and a job that names a library its worker does not have
fails with `invalid_library`. Libraries that are added or changed take effect when the workers restart.

Install libraries by mounting a folder (`docker-compose.yml` has an example) or by building a small image of your own:

```dockerfile
FROM ghcr.io/weyer-data-engineering/cad-ingest:latest
COPY acme-pid /libraries/acme-pid
```

Libraries that a job brings along (`library_urls`) are downloaded and read in its work-horse, under the same time and
memory limits as the file, and never stored; so is a library that a job has checked (`check_library`). Reading a
library of 540 symbols takes about 0.4 s. How to write a library, check it and build one from existing CAD blocks is
in [Symbol libraries](symbol-libraries.md).

## Execution, failures and restarts

A job runs in an RQ work-horse (a forked process of its own, in its own process group) which

1. sets `oom_score_adj=1000` and `RLIMIT_AS` (`MEMORY_LIMIT_MB`), so the kernel's OOM killer picks a horse, never the
   worker, and a runaway allocation ends as `out_of_memory`;
2. streams `source_url` into a private temp dir (`cad-<job id>`, removed afterwards in every case) with the size limit
   enforced while streaming;
3. converts (`extract`, then `preview`), `PUT`s the preview to `preview_url`;
4. stores the result in Redis and queues the callback.

What happens on failure:

- **The file's fault** (`unsupported`, `unreadable`, `too_large`, `timeout`, `out_of_memory`, also a horse that crashed
  or was killed by the kernel while its worker lived): the job fails at once, `retryable: false`.
- **Not the file's fault** (download or preview upload fails with a connection error, `5xx`, `408`, `429`; a work-horse
  lost to a restart): RQ runs the job again, waiting `RETRY_DELAY_SECONDS` x 1, 4, 16 between runs, up to
  `MAX_ATTEMPTS` runs. While it waits the job is `queued`. After the last run it fails with `retryable: true`.
- **A job abandoned by a dying worker** (container killed or restarted, node lost): the worker's heartbeat stops. About
  70 seconds later RQ's registry clean-up (every 30 seconds, by any live worker) notices the abandoned job and
  re-queues it while it has runs left (the converter's exception handler keeps the job document in step); otherwise it
  fails with `internal`, `retryable: true`. So after a worker restart interrupted jobs are running again within about
  two minutes. A graceful stop (`SIGTERM`) lets running conversions finish first, so give the container a
  `stop_grace_period` that fits your files; what is still running afterwards is killed and handled as above.
- **Not enough free disk** (below `MIN_FREE_DISK_MB`, or the download would leave less): not a failure; the job is
  queued again after `RETRY_DELAY_SECONDS` without using an attempt, and again while the disk stays full.

What survives which restart:

| Restart of | Queued jobs | Running jobs | Finished results | Callbacks not yet delivered |
|---|---|---|---|---|
| api | kept | keep running | kept | keep being retried |
| worker | kept | re-run within about two minutes (or finish first on a graceful stop) | kept | keep being retried |
| Redis | kept if Redis persists (AOF/RDB on its volume); the api answers `503` meanwhile and workers reconnect | as before | as before | as before |
| Redis without persistence | lost; a client that checks its open jobs gets `404` and submits again | lost | lost | lost |

## Scaling

Add worker containers (or replicas): they all listen on the same Redis queues, so the capacity is
`MAX_CONCURRENT_CONVERSIONS x number of worker containers`. Add api replicas behind a load balancer as needed; they
share no state. Size the worker container for `MAX_CONCURRENT_CONVERSIONS` of your largest files at the same time:
the memory cap is per work-horse (85 % of the container each, since it caps address space, not real use); if the
container is too small the kernel kills one horse (`out_of_memory`) and the others continue. Disk, worst case:
`MAX_CONCURRENT_CONVERSIONS x MAX_FILE_SIZE_BYTES` in the worker's temp dir (plus the previews being sent). Redis holds
a job's markdown for `RESULT_TTL_SECONDS`: up to `MAX_MARKDOWN_CHARS` per job.

## Kubernetes

A Helm chart is published with every release, with the version of the release and its image:

```bash
helm install cad-ingest oci://ghcr.io/weyer-data-engineering/charts/cad-ingest --version 1.2.3 \
  --namespace cad --create-namespace \
  --set redis.existingSecret=cad-ingest-redis
```

Clients in the cluster reach the job API at `http://cad-ingest.<namespace>.svc.cluster.local:8080`. The chart installs
no Redis and no ingress: bring a Redis 6 or later, and keep the service internal. It runs two api pods, spread over
zones and nodes with a pod disruption budget, and one worker pod. The pods run as user 10001 with a read-only root
filesystem, write only to an `emptyDir` at `/tmp` and get no service account token. The worker shares its process
namespace, so the helper processes of killed conversions are reaped.

| Value | Default | Meaning |
|---|---|---|
| `redis.url` | | URL of a Redis without a password, e.g. `redis://redis-master:6379/3` |
| `redis.existingSecret`, `redis.secretKey` | key `redis-url` | a Secret that holds the URL, for a URL with a password; takes precedence over `redis.url` |
| `apiToken.existingSecret`, `apiToken.secretKey` | key `apiToken` | a Secret that holds the bearer token for `/jobs` (`API_TOKEN`); without it there is no authentication |
| `image.tag`, `image.digest` | chart version | the image to run; set `digest` to pin it |
| `maxFileSizeBytes` | `524288000` | `MAX_FILE_SIZE_BYTES` |
| `api.replicaCount`, `api.maxQueuedJobs` | `2`, `10000` | api pods and `MAX_QUEUED_JOBS` |
| `worker.replicaCount`, `worker.maxConcurrentConversions`, `worker.inspectWorkers` | `1`, `2`, `1` | worker pods, conversions in parallel per pod, and workers per pod for questions about 3D models alone |
| `worker.resources` | 10 Gi memory limit | 85 % of the memory limit is each conversion's cap; `worker.memoryLimitMb` sets `MEMORY_LIMIT_MB` instead |
| `worker.conversionTimeoutSeconds`, `worker.resultTtlSeconds`, `worker.ocrLanguages`, `worker.defaultSymbolLibraries` | as in the table above | the settings of the same names |
| `worker.profiles` | `{}` | profiles of kinds of drawing, file name to TOML text; mounted at `/profiles` with `PROFILES` set |
| `worker.extraVolumes`, `worker.extraVolumeMounts` | `[]` | further volumes, e.g. your own symbol libraries at `/libraries` |
| `api.extraEnv`, `worker.extraEnv` | `[]` | any other setting of the table above |

All values are in [`charts/cad-ingest/values.yaml`](../charts/cad-ingest/values.yaml). Scale with
`worker.replicaCount`; give every worker the same symbol libraries and profiles.

## Isolation

The C++ parsers read untrusted files. Every job runs in its own work-horse process (its own process group) with a hard
timeout and an address-space limit; a crash or runaway file ends the job (`unreadable`, `timeout`, `out_of_memory`) and
never affects the worker, the api or other jobs. Downloads are streamed to a temp directory that is removed afterwards.
The file name of a job is never used as a path, and URLs (which carry signatures) are never logged, only their host.

See also [SECURITY.md](../SECURITY.md) for deployment advice.
