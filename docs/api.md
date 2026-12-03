# Job API

cad-ingest is driven by a small JSON API. A client submits a job that names the file and where to fetch it, the worker
downloads it, converts it, uploads the preview or result to presigned URLs, keeps the markdown in Redis and calls the
client back. Interactive documentation is served at `/docs` (OpenAPI).

## Endpoints

JSON. If `API_TOKEN` is set, every `/jobs` call needs `Authorization: Bearer <token>` (`401` otherwise).

`POST /jobs`

```json
{
  "external_id": "drawing-42:1",
  "file_name": "part.step",
  "source_url": "https://...",
  "operations": ["extract", "preview"],
  "preview_url": "https://...",
  "plan_url": "https://...",
  "result_url": "https://...",
  "options": {"paper": "A3", "scale": 50, "dpi": 300, "drawing": "auto", "libraries": ["din-10628"]},
  "library_urls": ["https://..."],
  "callback_url": "https://...",
  "priority": "interactive",
  "reviewer": {"base_url": "https://llm.example.com/v1", "api_key": "...", "model": "..."}
}
```

| Field | |
|---|---|
| `external_id` | idempotency key: an existing job with the same key that is not finished (`queued`, `running`) is returned instead of a second one |
| `file_name` | its extension decides the format (see Formats); for `check_library` it is `.zip` or `.dxf` |
| `source_url` | presigned `GET` of the original |
| `operations` | `extract`, `preview` and/or `vectorize`, at least one. `vectorize` is required for photos and scans and allowed only for them. Or `check_library` alone: the file is a symbol library to read and describe (see [Checking a library](#checking-a-library)). Or `inspect` alone, for 3D models: views and measurements (see [Inspecting a 3D model](#inspecting-a-3d-model)) |
| `preview_url` | presigned `PUT` target of the preview, required with `preview`. The converter sends `Content-Type` `application/pdf` (2D, photos and scans) or `model/gltf-binary` (3D). A 3D preview is binary glTF with +Y up; in an IFC preview every element is a node named `<name> <GlobalId>` whose mesh has `extras` with `name`, `guid`, `type` (IFC class), `storey`, `material` and `properties` (up to 30 property and quantity values by name, all strings), each left out when empty |
| `plan_url` | optional, only with `preview`: presigned `PUT` target of the interactive plan of a 2D drawing (`Content-Type` `model/gltf-binary`), made next to the PDF, see [Plan previews](#plan-previews). Ignored for files that are no 2D drawing |
| `result_url` | presigned `PUT` target of the ZIP of `vectorize` (`Content-Type` `application/zip`), required with `vectorize` |
| `options` | optional, for `vectorize`: `paper` the drawing is printed on (`A0` ... `A4`, default `A3`), `scale` denominator (e.g. `50` for 1:50; read from the title block if not set), `dpi` of a scan without visible paper edges, `drawing`: `building` (floor plan, section), `pid` (P&ID), `electrical` (circuit diagram), `site` (site plan) or `auto` (default, recognised from the texts by the built-in [profiles](profiles.md)), `libraries`: ids of installed symbol libraries to recognise symbols from (see `GET /libraries`; at most 20, earlier ones win on equal block names; default: `DEFAULT_SYMBOL_LIBRARIES`); each is used on the kind of drawing it is for (`drawing`: P&IDs, floor plans), `pages`: the pages of a PDF or TIFF to convert, counted from 1 (default: all, at most `MAX_SCAN_PAGES`), `on` and `off`: steps of the recognition to switch on or off by name, at most 20 in each (listed below the table; `400` for an unknown name). For `check_library`: `self_test` (default `false`) also tests the library on simulated scans and photos, which takes from half a minute to the whole time limit of the job (see [Checking a library](#checking-a-library)), and `scale` is then the drawing scale for a library of real-size blocks (default `50`) |
| `library_urls` | optional, only with `vectorize`: presigned `GET`s of symbol libraries the job brings along, a library ZIP or a DXF (at most 10, each up to `MAX_LIBRARY_SIZE_BYTES`). They come before the installed `libraries`; the default libraries are only used when the job names none at all. See [Symbol libraries](symbol-libraries.md) |
| `callback_url` | optional, see Callback |
| `priority` | `interactive` (default) or `bulk` |
| `tables` | optional, only with `extract` (default `false`): for IFC and B-rep models also the element tables, see [Element tables](#element-tables) |
| `cache_key` | optional, for 3D models: names this version of the file (for example its id and a hash of its content, at most 200 characters). The worker keeps the inspection model of the file under it, built by `extract` or `inspect`, so that later `inspect` jobs with the same key do not download and read the file again. Use a new key when the file changes |
| `inspect` | required with `inspect` and only allowed with it: `requests` (1 to 8 views and measurements) and optionally `models`, further model files inspected together with this one, see [Inspecting a 3D model](#inspecting-a-3d-model) |
| `reviewer` | optional, only with `vectorize`: a vision model behind an OpenAI-compatible endpoint (`base_url` up to `/v1`, `api_key`, `model`, optionally further `headers` such as the customer a LiteLLM proxy books the calls to, and optionally `user`, at most 256 characters, sent as the `user` of each call: whom the calls are made for, by which a LiteLLM proxy books and limits spend), such as a LiteLLM proxy, that is asked about the texts and symbols to check. It sees only a crop around each of them (at most 40 per page); with the step `review_handwriting` also the image of each handwritten note (at most 20 per page, up to 1600 px on its longer side), which can show a large part of the sheet. The key is kept only until the job ends; it is never returned or logged. See `review` below |

The steps of the recognition that `options.on` and `options.off` take (`vectorize` only; see [Steps that can be
switched](photos-and-scans.md#steps-that-can-be-switched) for what each does and why a step is off by default):

- on by default: `paper_edge`, `colour_guard`, `letter_rows`, `freehand`, `pencil_guard`, `merge_where_drawn`,
  `linetypes`, `oblique_text`, `text_direction`, `lookalike_tokens`, `hatching`, `text_on_pipes`, `vocabulary`,
  `dimensions`, `dimension_fit`, `symbol_context`, `attributes_inside`, `dedupe`, `splines`, `square_lines`,
  `title_block`, `unclassified` and `width_calibration`;
- off by default: `freehand_strokes`, `leaders`, `symbols_first`, `framed_letters`, `short_strokes`, `sheet_sizes`,
  `pens`, `read_handwriting` and `review_handwriting`.

A name that is unknown, or in both lists, gives `400`. The profile of a kind of drawing switches some steps off on its
kind (`dimensions` on P&IDs and circuit diagrams, see below), unless the job names them in `options.on`.

Answers: `202 {"id","status":"queued"}`; `200` with the existing job for a repeated `external_id`; `400` invalid body
(`{"detail": "..."}`), also for a library in `options.libraries` that the workers do not have and for `check_library`
with another operation; `401`; `415` unsupported extension, or `vectorize` missing for a photo or given for a CAD file,
or a file other than a ZIP or DXF for `check_library`; `503` with `Retry-After: 15` when Redis is unavailable or
`MAX_QUEUED_JOBS` jobs are waiting.

`GET /jobs/{id}` -> `200`, `404` unknown or expired:

```json
{
  "id": "...", "external_id": "...", "status": "queued|running|succeeded|failed|cancelled",
  "attempts": 1, "operations": ["extract", "preview"], "kind": "DRAWING_2D|MODEL_3D|SCAN_2D", "format": "step",
  "markdown": "...", "preview_content_type": "model/gltf-binary", "plan_content_type": "model/gltf-binary", "result_content_type": "application/zip",
  "library": {"id": "...", "...": "..."},
  "tables": [{"name": "elements", "description": "...", "columns": [{"name": "id", "type": "TEXT"}], "rows": [["..."]]}],
  "inspection": {"model": {"...": "..."}, "results": [{"type": "view", "...": "..."}]},
  "warnings": [],
  "error": {"code": "...", "message": "...", "retryable": false}
}
```

`markdown` is there when the job succeeded and `extract` was requested (it may be empty); `preview_content_type` when it
succeeded and `preview` was requested (the preview has been uploaded by then); `plan_content_type` when the plan
preview of a `plan_url` was uploaded too (a drawing the plan preview fails for keeps its PDF, with a warning);
`result_content_type` likewise for
`vectorize`; `library` when a `check_library` job succeeded (see [Checking a library](#checking-a-library)); `tables`
when `extract` with `tables` found element tables; `inspection` when an `inspect` job succeeded; `error` when it
failed. `kind` is not set for `check_library`, since a library is no drawing. Results are kept
for `RESULT_TTL_SECONDS`. `attempts` counts the runs (re-runs after infrastructure failures included).

| `error.code` | Meaning | `retryable` |
|---|---|---|
| `unsupported` | extension not (or no longer) supported | no |
| `unreadable` | corrupt file, no geometry, parser error or crash | no |
| `too_large` | larger than `MAX_FILE_SIZE_BYTES` (from `Content-Length` or while streaming) | no |
| `timeout` | ran longer than `CONVERSION_TIMEOUT_SECONDS` | no |
| `out_of_memory` | needs more than `MEMORY_LIMIT_MB`, or the kernel killed the work-horse | no |
| `source_unavailable` | the download failed (after `MAX_ATTEMPTS` runs, or at once for a 4xx such as an expired URL) | yes |
| `preview_upload_failed` | the `PUT` failed (same rule) | yes |
| `result_upload_failed` | the `PUT` of the `vectorize` result failed (same rule) | yes |
| `library_unavailable` | the download of a library in `library_urls`, or of the library to check (`check_library`), failed (same rule as `source_unavailable`) | yes |
| `invalid_library` | a library in `library_urls` or the library to check is not a usable symbol library or larger than `MAX_LIBRARY_SIZE_BYTES` (or its check too large, see [Checking a library](#checking-a-library)), or a library in `options.libraries` is not installed on the worker; the message says why | no |
| `internal` | the worker was lost on the last attempt | yes |

`retryable` tells the client that submitting again (with fresh URLs) may help.

`DELETE /jobs/{id}` -> `204`, `404` unknown. Queued (or waiting for a re-run): removed from the queue. Running: the
work-horse and its children (e.g. `dwg2dxf`) are killed within about a second (RQ's stop-job command). Finished: the
stored result is deleted. A queued or running job is kept as `cancelled` for `RESULT_TTL_SECONDS` (GET shows it) and
frees its `external_id`. No result is stored and no callback is sent for a cancelled job.

`POST /jobs/status` with `{"ids": ["<job id>", ...]}` (at most 500 ids, `400` above) -> `200 {"jobs": [...], "missing":
["<id>", ...]}`: the same objects as `GET /jobs/{id}` but without `markdown`, `tables`, `library` and `inspection`, in
one Redis round trip, so a reconciler can check thousands of open jobs with a few requests; `missing` are unknown or
expired ids. Fetch these fields with `GET /jobs/{id}` for the jobs that succeeded.

`GET /health` -> `{"status":"ok","version":"...","redis":"ok","queued":{"interactive":n,"bulk":n,"inspect":n},"running":n,"workers":n}`
(`running` counts running jobs, `workers` the registered RQ workers); `503` when Redis is unreachable.
`GET /formats` -> `{"DRAWING_2D":[...],"MODEL_3D":[...],"SCAN_2D":[...]}` (`SCAN_2D`: photos and scans, `vectorize` only).

`GET /libraries` (needs the API token like `/jobs`) -> the symbol libraries the workers have installed and the default
ones; `503` before any worker has started:

```json
{"libraries": [{"id": "building-symbols", "name": "Marks of building drawings and site plans (starter library)",
                "version": "1.0.0", "licence": "Apache-2.0", "drawing": ["building", "site"], "size": "printed",
                "symbols": [{"name": "NORTH_ARROW", "description": "North arrow"}, ...]},
               {"id": "din-10628", "name": "P&ID symbols after DIN EN ISO 10628-2 (starter library)",
                "version": "1.1.0", "licence": "Apache-2.0", "drawing": ["pid"], "size": "printed",
                "symbols": [{"name": "GATE_VALVE", "description": "Gate valve"}, ...]},
               {"id": "floor-plan", "name": "Floor plan fixtures (starter library)", "version": "1.0.0",
                "licence": "Apache-2.0", "drawing": ["building"], "size": "real",
                "symbols": [{"name": "WC", "description": "Toilet"}, ...]}, ...],
 "default": ["din-10628", "floor-plan", "iec-60617", "building-symbols"]}
```

```bash
curl -X POST http://localhost:8080/jobs -H 'Content-Type: application/json' -d '{"external_id":"part-1",
  "file_name":"part.step","source_url":"https://storage/part.step?sig=...","operations":["extract"]}'
curl http://localhost:8080/jobs/<id>
curl -X POST http://localhost:8080/jobs -H 'Content-Type: application/json' -d '{"external_id":"plan-1",
  "file_name":"plan.heic","source_url":"https://storage/plan.heic?sig=...","operations":["vectorize","extract"],
  "result_url":"https://storage/plan.zip?sig=...","options":{"paper":"A3"}}'
curl -X POST http://localhost:8080/jobs -H 'Content-Type: application/json' -d '{"external_id":"pid-7",
  "file_name":"pid.jpg","source_url":"https://storage/pid.jpg?sig=...","operations":["vectorize"],
  "result_url":"https://storage/pid.zip?sig=...","library_urls":["https://storage/acme-pid.zip?sig=..."],
  "options":{"paper":"A1","libraries":["din-10628"]}}'
```

The `report.json` in the ZIP of `vectorize` lists the libraries that were used for the kind of drawing (`libraries`:
id and version) and, for every placed symbol, the library it came from. The default libraries include
`building-symbols` (north arrow, axis and section marker on floor plans, sections and site plans): a job that names
no libraries now gets these marks of building drawings and site plans as blocks too, with the axis or the section
letter as attributes. A job that names its libraries is unchanged.

What a person should check is listed under `review`, least confident first: texts that could not be read reliably,
symbols that may be the wrong ones and dimensions to check (see below), each with its `kind` (`text`, `symbol` or
`dimension`), `what` was recognised (the text, the symbol's name or the dimension's value), `why` it is doubtful,
where it is (`x`, `y` in sheet millimetres) and its `confidence` (0 to 100). Every symbol has its `confidence` (the
share of its outline found in the scan, in percent) and its `doubt` (`null`, or why to check it); in the DXF a symbol
to check is on the layer `P2C-SYMBOL-CHECK`, and the markdown has a section
`Symbols to check (uncertain recognition)`. The fields, the layer and the section are new; a client that does not know
them can ignore them.

Linework that looks like a symbol but was recognised as none of the libraries' (see [Symbols not
classified](photos-and-scans.md#symbols-not-classified)) stays linework, on the layer `P2C-SYMBOL-UNCLASSIFIED` of the
DXF: a symbol the libraries lack, or one of theirs that was missed. `report.json` lists each such cluster under
`unclassified` with its `box_mm` (x0, y0, x1, y1 on the sheet) and `why` it looks like a symbol (for example
`"4 strokes with 2 closed shapes, recognised as no symbol of the libraries"`; the box gives its size), the markdown has
a section `Symbols not classified (no library symbol recognised)`, and `warnings` says how many there are.
`options.off` with `unclassified` leaves the linework on its usual layers. The step `symbols_first` in `options.on`
matches symbols before the texts are taken as read (see [Symbols before text](photos-and-scans.md#symbols-before-text)),
and `short_strokes` in `options.on` keeps short strokes across a line, such as dimension ticks. The field, the layer,
the section, the warning and the three step names are new; a client that does not know them can ignore them.

A job with a `reviewer` asks that model about the elements to check, least confident first. For a text it sends a crop
of the text and the reading and asks for the text as printed; the answer is taken if it is one line about as long as the
reading (half to twice), and the text is then no longer uncertain. For a symbol it sends a crop of the symbol and the
library's drawing of it and asks yes or no; a yes confirms the symbol, a no stays to check with that as its `doubt`.
Everything else stays as it was. `report.json` then has `reviewer` with the `model`, how many elements were `asked`, and
how many were `confirmed`, `corrected`, `kept` or left `unanswered`; with the step `review_handwriting`, `asked`,
`kept` and `unanswered` count the notes too, and `read` the notes it read. A model that cannot be reached gives a
warning naming its host, and the job still succeeds.

A large drawing printed small, such as an A1 P&ID on A3, is recognised at its drawn size (see [Print
size](photos-and-scans.md#how-it-works)): `report.json` has `printed`, the share of its drawn size the sheet shows it at
(1 for a drawing printed at its size, 0.5 for A1 on A3), and the DXF is at the drawn size, so its texts and symbols have
the sizes they were drawn with. Positions in `report.json` stay in sheet millimetres. The field is new; a client that
does not know it can ignore it.

The title block of a photo or scan is read as a table (see [Output](photos-and-scans.md#output)). Where one was
found, `report.json` has `title_block` with its `box_mm` (x0, y0, x1, y1 in sheet millimetres), the `rows` and `cols`
of its grid and its `cells`, each with its `row` and `col` (from 0, top left), `row_span` and `col_span`, `box_mm`,
`text` (the texts in the cell, in reading order) and `uncertain` (a text in it is to be checked). The DXF has the
lines of the title block on the layer `P2C-TITLEBLOCK` instead of the layer of their kind (`P2C-LINE`, and on floor
plans and P&IDs often `P2C-WALL` or `P2C-PIPE`), and the markdown has a section `Title block` with the table. The
field, the layer and the section are new; a client that does not know them can ignore them. `options.off`
`["title_block"]` leaves the lines where they were.

On a scanner lid about as grey as its paper, the paper of a scan is found by its straight edges (step `paper_edge`).
A `dpi` given in `options` or stored in the file must then agree with the paper found within 1 %; otherwise the
`dpi` is used, as before.

Markups added by hand on a print (pen notes, clouds, strike-outs, highlighter in colour; notes, clouds and freehand
hatching in black or pencil) are kept apart from the drawing (see [Markups](photos-and-scans.md#markups)): the DXF has
them on the layers `P2C-MARKUP`, `P2C-HIGHLIGHT` and `P2C-MARKUP-TEXT`, `report.json` lists them under `markups`
(`kind` `note` or `highlight`, `box_mm`, `color`, the handwriting `reading` or `null`, the printed `texts` and symbol
tags they cover and their `image`), the ZIP holds an image `markup-k.png` of each one, and the markdown has a section
`Markups (added by hand)`. The fields and files are new; a client that does not know them can ignore them.
Handwriting is no longer read by default (`reading` is `null`): what Tesseract read in it was mostly wrong. The step
`read_handwriting` in `options.on` reads it as before. A job with a `reviewer` and the step `review_handwriting` in
`options.on` has the vision model read each note (at most 20 per page) from its image `markup-k.png`: the reading is
the note's `reading`, a text marked to check on `P2C-MARKUP-TEXT`, and the markdown line says "read by the reviewer
model, to check". An answer that starts with `UNREADABLE` or is not one line of at most 200 characters is no reading.
Each markup has `read_by`: `tesseract`, `reviewer` or `null` (not read), and `reviewer` in `report.json` counts the
notes `read`. The fields are new; a client that does not know them can ignore them.

Texts are read at any angle, not only horizontally and vertically: a street name or a parcel number turned to its
street or parcel on a site plan is read along it. Its `angle` in `report.json` (degrees, counter-clockwise; 0 reads
from left to right, 90 from bottom to top) can then be any value from -180 to 180, such as `-20.5`, or `-90` for a text
that reads from top to bottom, and the DXF text has that rotation. Before, it was 0 or 90 only. The steps
`oblique_text`, `text_direction` and `framed_letters` can be named in `options.on` and `options.off` (see [Steps that
can be switched](photos-and-scans.md#steps-that-can-be-switched)).

The steps `symbol_context` (on by default) and `sheet_sizes` (off by default) can be named in `options.on` and
`options.off` too: `symbol_context` places no orifice plate where a line runs on through it (the two bars of a flange)
and no flow arrow on strokes that are a hairline or part of a larger figure (the marks of a signal line, one triangle
of a valve); `sheet_sizes` holds each symbol against the size of its own kind on the sheet, for sheets that draw their
valves much smaller than their bubbles. It is off by default, as on a dense sheet with many small marks false arrows at
their own small size confirm each other's size. The `symbols` of `report.json` keep their shape; there are fewer wrong
ones.

Dimensions of floor plans and sections (a dimension line with its terminators, extension lines and value, see
[Dimensions](photos-and-scans.md#dimensions)) are linear DXF dimensions on the layer `P2C-DIMENSION`, with the value as
read as their text; those to check (a value read unreliably, missing, not fitting the length at the drawing's scale or
read with another decimal separator than the other numbers of the sheet) are on `P2C-DIMENSION-CHECK`, and a warning of
the job says how many there are. `report.json` lists them under `dimensions` (`value`, `ends_mm`, `measured_mm`,
`offset_mm`, `length_mm`, `angle`, `terminator`, `uncertain`, `doubt`), `counts` has `dimensions`, and those to check
are in `review` with the `kind` `dimension`. Their values are still listed in `texts`, counted in `counts.texts` and in
the markdown's texts; the markdown has the sections `Dimensions` and `Dimensions to check (uncertain recognition)` as
well. A value read unreliably is to check with its dimension: it is in `review` with the `kind` `dimension`, not
`text`, and counted in the job's warning about dimensions, not in the one about texts. The fields, layers and sections
are new; a client that does not know them can ignore them. With the step `dimensions` in `options.off`, they stay
lines and texts as before.

With the step `dimension_fit` (on by default), `measured_mm` are the points on the objects the dimension measures (a
wall face, a corner, the jamb of an opening) where its extension lines point at one within reach, and `offset_mm` is
how far from them its extension lines start (0 where they start at them; DIMEXO in the DXF). The objects are moved so
that each dimension measures its value exactly at the drawing's scale (`length_mm` is then the value at the scale);
one whose value does not fit, or does not add up with the others along it, moves nothing and is to check, the second
with the `doubt` "its value does not add up with the other dimensions along it". `offset_mm` is new; with the step in
`options.off`, `measured_mm` are where the extension lines start and `offset_mm` is 0, as before.

A profile can switch steps off for its kind of drawing (see [Profiles](profiles.md)): on P&IDs and circuit diagrams the
step `dimensions` is off, so their line numbers and values stay texts and lines. A job that names a step in
`options.on` keeps it on. `report.json` has `steps_off_by_kind`, the steps the kind switched off (`[]` where none),
and the markdown has a line `- Steps switched off for this kind of drawing: dimensions (options.on switches them on)`.
The step `pencil_guard` (on; `options.off` keeps the former behaviour) keeps print from being taken for pencil marks:
fewer false notes in `markups`. The field, the line and the step are new; a client that does not know them can
ignore them.

Hatching that the text recognition read as text ("IIII", "////"), such as the hatching of a cut slab or wall in a
section, is traced as lines (see [Text](photos-and-scans.md#how-it-works)): it is no longer a text to check on
`P2C-TEXT-CHECK` nor listed under `review`, and its lines join the outline they end on. The step `hatching` in
`options.off` keeps the former behaviour. Nearly parallel lines are joined where they are drawn, so dense hatching is
no longer moved across the line it ends on, and a long line keeps its angle beside a short piece of the same
direction; `merge_where_drawn` in `options.off` keeps the former behaviour.

The bars of a flange across a pipe are no longer read as letters ("H", or "HH" joined to a line label), and a valve read
as letters between two pipes can be placed as its symbol (step `text_on_pipes`); the number of an instrument bubble
is no longer taken from a text that runs out of its ring, nor from one read with the bars of a flange that touch the
ring from outside (step `attributes_inside`). Both steps can be named in `options.off` to keep the former behaviour
(see [Steps that can be switched](photos-and-scans.md#steps-that-can-be-switched)).

Lines that are not continuous are told apart (see [How it works](photos-and-scans.md#how-it-works)): in the DXF of
`vectorize` they have the linetype `DASHED`, `DASHDOT` or `DOT`, each scaled to the pattern measured on it (the
entity's linetype scale), still on the layer `P2C-DASH` (or the layer of their kind, such as `P2C-SIGNAL`). With the
step `linetypes` off they keep the linetype `P2C_DASH`, as before. Free curves traced as short straight pieces, such
as contour lines, are `SPLINE` entities through fit points on `P2C-CURVE`. The pen of each element is measured on the
grey image. The linetypes and splines are new; a client that cannot read splines switches the step `splines` off, and
such curves stay polylines.

PDF and TIFF scans may have several pages, and each page with a drawing is converted. The first one goes to the root
of the ZIP (`plan.dxf`, `plan.pdf`, `overlay.png`, `underlay.png`, `report.json`), every further page n to the folder
`page-n/` with the same files. Each `report.json` has its `page` and the `pages` converted (counted from 1). The
preview holds one page per drawing, and the markdown has a section `## Page n of m` for each one. A job converts at
most `MAX_SCAN_PAGES` pages and leaves out the pages it would not finish within `CONVERSION_TIMEOUT_SECONDS`; pages
without a drawing, pages left out and pages asked for that the file does not have are named in `warnings`. A single
image gives the same ZIP and markdown as before.

A PDF page drawn in vectors, such as a CAD export, is read as it is instead of being recognised on an image (see
[Vector PDFs](photos-and-scans.md#vector-pdfs)): the DXF keeps the exact geometry, colours, pen widths and CAD layers,
and the markdown lists the layers. `paper` and `dpi` do not apply, and no symbols are placed (`libraries` is empty).
Its `report.json` has `sheet` `page`, the page size in `sheet_size_mm` and `paper` (`null` where the page is no
standard size).

## Plan previews

The plan preview lets a viewer show a 2D drawing like a 3D model: objects to pick, lengths to measure, layers to switch
off. It is binary glTF, drawn by the same renderer as the PDF (texts are filled outlines; blocks, hatches and
dimensions look as in CAD), of the first layout with content (model space when it has any).

- The plan lies in the ground plane: drawing (x, y) is glTF (x, 0, -y), so a viewer looking down sees it upright.
  Coordinates are relative to the centre of the drawing (`origin`), in metres when the drawing names its unit
  (`$INSUNITS`), else in drawing units. A unit that would make the drawing wider than 10 km counts as wrong (many
  exporters write metres for millimetres): lengths are then in drawing units, with a warning.
- One node per layer, named like the layer, with up to two indexed primitives: `TRIANGLES` (fills and texts) first,
  then `LINES`. Colours are RGBA vertex colours (`COLOR_0`) for white paper, as in the PDF; white is drawn black.
- Every vertex has the custom attribute `_PART` (float), the number of the object it belongs to. An object is a
  top-level entity: a block reference is one object with its attributes, a dimension one object with its text.
- The scene's `extras.plan` describes the drawing: `unit` (`m` or empty), `origin` (the centre in plan units, to add
  for coordinates of the drawing), `layout`, and `parts`, one entry per object number with `name`, `layer`, `type`
  (DXF entity type), and where it applies `block`, `attributes` (up to 30, by tag), `text` (up to 200 characters).
  After 100,000 objects the rest are drawn but grouped as one object per layer (`type` `LAYER`), with a warning.

## Inspecting a 3D model

Operation `inspect` answers questions about a 3D model (any `MODEL_3D` format) with views and measurements. The worker
builds an inspection model of the file once: every part instance with a stable id, its name, type, storey or assembly
path and material, triangulated finely enough to measure on. With a `cache_key` the model stays on the worker's disk
(`MODEL_CACHE_DIR`, at most `MODEL_CACHE_MB`), so the next job with the same key answers in a second or two without
downloading the file. An `extract` job with a `cache_key` builds it too, ready for the first question.

```json
{
  "external_id": "question-17",
  "file_name": "Clinic_Architectural.ifc",
  "source_url": "https://...",
  "operations": ["inspect"],
  "cache_key": "file-42:9f86d081",
  "inspect": {
    "models": [{"file_name": "Clinic_HVAC.ifc", "source_url": "https://...", "cache_key": "file-43:2c26b46b"}],
    "requests": [
      {"type": "view", "direction": "iso", "highlight": ["file:2 & IfcFlowSegment"]},
      {"type": "view", "direction": "plan", "storey": "Second Floor"},
      {"type": "measure", "measure": "clashes", "parts": ["IfcFlowSegment"], "to": ["IfcWall", "IfcBeam"],
       "tolerance": 0.02}
    ]
  }
}
```

**Units.** Every length in a request and in a result is in the unit of the model: mm for B-rep models (STEP, IGES,
BREP), m for IFC, and the numbers of the file for meshes, which carry no unit ("file units"). Areas and volumes follow
(mm², mm³ or m², m³). Coordinates are model coordinates, Z up (meshes in a Y-up format are turned to Z up).

**Parts and selectors.** A part is one placed instance: an IFC element (its id is the `GlobalId`), one instance of a
CAD part (`P1`, `P2`, ... in reading order, the same in every job and in the element tables), one node of a mesh scene
(`P1`, ...). Views and measurements choose parts with selectors. A list means any of them; `&` inside one selector
means all of its terms:

| Selector | Chooses |
|---|---|
| `id:P12`, or the id alone | the part with this id |
| `type:IfcDoor`, or `IfcDoor` | parts of this IFC class and its subclasses (`IfcWall` includes `IfcWallStandardCase`); `part` for CAD parts |
| `storey:Second Floor` | parts on this storey (exact name, else part of it) |
| `name:P-301` | parts whose name contains the text (case does not matter) |
| `path:Pump` | CAD parts whose assembly path contains the text |
| `material:concrete` | parts whose material contains the text |
| `file:2` or `file:HVAC` | parts of the second model file (the job's own file is 1), or of the file whose name contains the text |
| any other text | a part id, else an IFC class if it starts with `Ifc`, else part of a name or assembly path |

IFC spaces and openings are drawn and measured only when a selector asks for them by id or type, or when nothing else
matches ("Kitchen" is a room). An unknown field (`colour:red`) answers the request with an error.

**More than one file.** `inspect.models` adds up to three further model files, for example the ventilation model next
to the architecture of the same building, so that clashes between the trades can be found. The files keep their own
coordinates (IFC files of one project share them); ids that are not unique across the files get the file number in
front (`2:P14`).

### Views

`{"type": "view", ...}` renders a PNG: orthographic, shaded, with outlines, a scale bar (valid for lengths parallel to
the image) and the axes.

| Field | |
|---|---|
| `direction` | `iso` (default, from front right above), `iso_front_left`, `iso_back_right`, `iso_back_left`, `front` (looking from -Y towards +Y), `back`, `left`, `right`, `top`, `bottom`, `plan` (floor plan, needs `storey`), or a vector `[x, y, z]` pointing from the model towards the viewer |
| `highlight` | selectors: these parts in orange, numbered; the rest is drawn faintly, so highlighted parts show through walls and casings |
| `highlight_2` | selectors: a second group in blue, such as the other side of a clash |
| `show_only` | selectors: draw only these parts (plus the highlighted ones) |
| `hide` | selectors: leave these parts out |
| `section` | `{"axis": "x"|"y"|"z", "at": <position>, "keep": "below"|"above"}`: cut the model open at a plane; cut faces are dark |
| `storey` | with `plan`: the storey whose floor plan is drawn, cut `cut_height` above its elevation (default 1.2 m) and down to 0.3 m below it, with the names of its rooms (a name that would overlap a larger room's is left out). Highlighted parts are drawn also above the cut, such as ducts below the ceiling |
| `focus` | default `true`: with a highlight, frame the highlighted parts and their surroundings instead of the whole model |
| `labels` | default: number up to 15 highlighted parts; `true` numbers up to 40, `false` none |
| `width`, `height` | pixels, 200 to 2000 (default 1400 x 1000) |

Result: `{"type": "view", "content_type": "image/png", "image": "<base64>", "legend": [{"n": 1, "id": "...", "name":
"...", "type": "...", "visible": true}], "shown_parts": 312, "scale": {"metres_per_pixel": 0.0066, "bar": "1 m"},
"notes": [...]}`. `legend` maps the numbers in the image to parts; a highlighted part that a section or floor plan cuts
away has `"n": null, "visible": false`. `notes` name selectors that chose nothing.

### Measurements

`{"type": "measure", "measure": "<name>", ...}`. Measured on the triangulated surface, which follows curved faces to
within about 0.05 % of the model's size. Every result has `units`.

| `measure` | Fields | Result |
|---|---|---|
| `overview` | | size, bounds, number of parts and triangles, parts per type, storeys with elevation and part count (IFC), assemblies, holes and PMI (B-rep) |
| `parts` | `parts` (all visible if not given), `limit` (default 200) | per part: size, bounds, surface area, volume (closed surfaces only); totals and totals per type |
| `distance` | `parts`, `to` (both required, different parts) | the smallest distance between the two groups, the two nearest points and the two parts; for one part each also the distance and offset of their centres |
| `clashes` | `parts` (all visible if not given), `to` (optional: only pairs between the two groups), `tolerance` (overlaps up to this depth count as touching, default 0), `clearance` (also report pairs closer than this) | pairs that overlap, deepest volume first: depth, overlap volume and box; counts per pair of types and per storey; with `clearance` also `close_list`. Overlaps of open surfaces (ducts without end caps) are reported with `"estimate": true` and the overlap of the boxes |
| `holes` | `parts`, `pins` (also list pins) | B-rep only: cylindrical bores grouped by diameter and depth, with start points and axes; a counterbore shows as a second, wider bore at the same place |
| `thickness` | `parts` (required, up to 50) | wall or plate thickness from rays sent inwards from 400 points: the most frequent value (`typical`), minimum and where it is, median, maximum |
| `section` | `axis`, `at` (required), `parts` | the parts the plane cuts, each with cut area, outline size, perimeter and number of pieces |
| `mass` | `parts`, `density` (kg/m³) | mass from volume and density; without `density` from the material name (steel, stainless steel, aluminium, concrete, timber, ...); parts with layered materials or open surfaces are listed in `without_mass` |

A request that cannot be answered (an unknown storey, a missing field, a selector that chooses nothing for
`distance`) gets `{"type": ..., "error": "<sentence>"}`; the job still succeeds with the other results. A model file
that cannot be read fails the job as with `extract` (`unreadable`, `source_unavailable`, ...).

The job's `inspection` is `{"model": {"parts", "kind" (cad, building, mesh), "unit", "size_m", "min_m", "max_m",
"storeys", "files"}, "results": [...]}`, one result per request, in order.

### Element tables

`extract` with `"tables": true` adds `tables` for IFC and B-rep models, for clients that answer questions with SQL.
Each table is `{"name", "description", "columns": [{"name", "type": "TEXT"|"REAL"|"INTEGER"}], "rows": [[...]]}`, at most
200,000 rows each (a warning says when a table was cut). Ids are those of the inspection model, so a row names the part
that a view highlights or a measurement measures.

| Model | Table | Rows |
|---|---|---|
| IFC | `elements` | every element and space: `id` (GlobalId), `ifc_type`, `predefined_type`, `name`, `object_type`, `type_name`, `storey`, `material` (layers joined with " / "), `tag`, `description` |
| IFC | `properties` | every property and quantity of the elements and their types: `id`, `set`, `property`, `value` (text), `number` (numeric values) |
| IFC | `storeys` | `id`, `name`, `elevation_m` |
| B-rep | `parts` | every part instance: `id`, `name`, `assembly`, `colour`, `size_x/y/z`, `center_x/y/z` (mm), `volume` (mm³), `area` (mm²), `holes` |
| B-rep | `holes` | `part_id`, `kind` (hole or pin), `diameter`, `depth`, start `x/y/z` and `axis_x/y/z` (mm) |
| STEP AP242 | `pmi` | semantic PMI: dimensions (`value` in mm or degrees, ± tolerances), geometric tolerances (`value` in mm, material condition, datums) and datums |

## Checking a library

A platform whose users bring their own symbol libraries can have each one checked before it uses it in
`library_urls`. The job names the library, a ZIP or a DXF (see [Symbol libraries](symbol-libraries.md)), like a file:

```bash
curl -X POST http://localhost:8080/jobs -H 'Content-Type: application/json' -d '{"external_id":"library-7:3",
  "file_name":"acme-pid.zip","source_url":"https://storage/acme-pid.zip?sig=...","operations":["check_library"],
  "options":{"self_test":false},"callback_url":"https://app/cad-callback"}'
```

The worker downloads the library (up to `MAX_LIBRARY_SIZE_BYTES`) and reads it in its work-horse, under the time and
memory limits of a conversion, as it reads a library in `library_urls`; nothing in it is run, and the file is not
kept. The job then has `library`: what `GET /libraries` lists for an installed library, the notes of `cad-ingest
library check` on what was ignored and what may keep a symbol from being found (`warnings`), and the results of the
self-test (`self_test`). `self_test` is `null` unless `options.self_test` asks for it, and also when the self-test
could not be done; the job's `warnings` then say why: `"Self-test skipped: the largest symbol does not fit on an A3
sheet twice"`, or `"Self-test: 2 of 2 sheets left out to stay within the time limit"` (see below).

```json
{"id": "...", "external_id": "library-7:3", "status": "succeeded", "attempts": 1, "operations": ["check_library"],
 "format": "zip",
 "library": {"id": "acme-pid", "name": "ACME P&ID symbols", "version": "2.1.0", "licence": "LicenseRef-ACME-internal",
             "drawing": ["pid"], "size": "printed",
             "symbols": [{"name": "MY_VALVE", "description": "Box valve"},
                         {"name": "VALVE_AT_PORT", "description": "Gate valve, inserted at a port"}],
             "warnings": ["VALVE_AT_PORT: the insertion point lies on a port; put it in the middle of the symbol, because a port is recognised by its direction from there"],
             "self_test": null},
 "warnings": []}
```

A bare DXF, or a ZIP with a `library.toml` at its top that has no `id`, is named after its file: here after
`file_name`, in `library_urls` after the last part of the URL's path. Give it the same file name in both, so that it
keeps its id.

A library is hostile input, and its check goes into the job, so it is cut to size: each text (the `name`, `version`
and `licence`, the names and descriptions of the symbols and the notes) to 300 characters, `symbols` to the first
1000 symbols and `warnings` to the first 100 notes. The job's `warnings` then say how many there were: `"Only the
first 1000 of 1520 symbols are listed"`, `"Only the first 100 of 1520 notes are listed"`. A check that is still larger
than 1 MB as JSON, which takes names or descriptions of hundreds of characters on most symbols, fails the job with
`invalid_library`. A `library.toml` may be at most 64 KB.

The self-test draws every symbol twice, as in the block and turned and mirrored, on A3 sheets of up to 48 symbols,
and reads a simulated 200 dpi scan (`scan`) and a simulated 12 MP phone photo (`photo`) of each sheet with this
library alone (see [Checking a library](symbol-libraries.md#checking-a-library)). Each sheet is read with the whole
library, so a sheet takes longer the more symbols the library has: on an idle machine about half a minute for a
small library such as the starter library, and minutes for a library of a few hundred symbols. A check without it
takes a second or two. The self-test keeps to the time limit of the job (`CONVERSION_TIMEOUT_SECONDS`): it leaves out
the sheets it would not finish, and when the time is up in the middle of a sheet, that sheet and the rest. The job
still succeeds with the format check and the sheets read, and its `warnings` say how many were left out, as in
`"Self-test: 9 of 12 sheets left out to stay within the time limit"`; so a large library is tested only in part.

```json
"self_test": {"sheets": 1, "scale": null, "drawn": 4, "found": {"scan": 4, "photo": 3},
              "extra": {"scan": 0, "photo": 0}, "seconds_per_sheet": {"scan": 9.5, "photo": 18.7},
              "symbol_seconds_per_sheet": {"scan": 0.4, "photo": 0.5},
              "symbols": [{"name": "MY_VALVE", "drawn": 2, "found": {"scan": 2, "photo": 2}, "mistaken_for": {}},
                          {"name": "VALVE_AT_PORT", "drawn": 2, "found": {"scan": 2, "photo": 1},
                           "mistaken_for": {"MY_VALVE": 1}}]}
```

| Field of `self_test` | |
|---|---|
| `sheets` | the A3 sheets drawn and read (not those left out) |
| `scale` | the drawing scale of the sheets for a library of real-size blocks (`options.scale`, default 50), else `null` |
| `drawn` | the symbols drawn on them |
| `found` | how many of them were found as themselves, in the scan and in the photo |
| `extra` | symbols found where none was drawn |
| `seconds_per_sheet`, `symbol_seconds_per_sheet` | the seconds to read one sheet, and of those the seconds of the symbol recognition |
| `symbols` | per symbol, for the symbols in `library.symbols`: how often it was `drawn` and `found` (0 for a symbol on a sheet left out), and which symbols it was `mistaken_for` how often |

A library that cannot be used fails the job with `invalid_library` and the reason as the `message`, as a library in
`library_urls` does; one that cannot be downloaded with `library_unavailable`:

```json
{"id": "...", "external_id": "library-7:4", "status": "failed", "attempts": 1, "operations": ["check_library"],
 "format": "zip", "warnings": [],
 "error": {"code": "invalid_library", "message": "acme-pid.zip: library.toml: 'size' must be one of printed, real: 'paper'", "retryable": false}}
```

## Callback

When a job ends (`succeeded` or `failed`) the converter `POST`s the same JSON as `GET /jobs/{id}` to `callback_url`.
It is sent by a short follow-up job on the `cad-callbacks` queue, outside the memory-limited work-horse of the
conversion. Any 2xx (200 and 202 alike) counts as delivered; connect and read timeout are 30 s each. Connection
errors, `5xx`, `408` and `429` are retried with doubling delays (`RETRY_DELAY_SECONDS` x 1, 2, 4, ...: 30 s ... 16 min,
six retries, about 30 minutes in total); any other answer, e.g. `410` for a file the client no longer knows, stops it.
For lost callbacks a client checks its open jobs with `POST /jobs/status` now and then: the result stays readable with
`GET` for `RESULT_TTL_SECONDS`.
