# Traffic Management UI

Local dashboard: <http://127.0.0.1:8010/>. This is an incremental refactor of the existing FastAPI and WebSocket application; it preserves the current video catalog, live inference controls and recorded-result formats.

## Related projects reviewed

The repository README documents were reviewed for product features and architecture. No source code from these projects was copied.

| Project | Useful features | Application to TrafficIntersect |
| --- | --- | --- |
| [OpenDataCam](https://github.com/opendatacam/opendatacam) | Counting lines, trajectories, modal split, turning counts, live and file sources, data export/API | Separate operational observation from traffic summaries. Add configurable counting lines and model-derived movement statistics in a later phase. |
| [Frigate](https://github.com/blakeblackshear/frigate) | Camera dashboard, review workflow, zones/masks, live restream, recordings and multi-camera review | Separate Operations, Events and Replay; keep source selection and playback state across navigation. A managed camera registry and persistent review states remain future work. |
| [Supervision](https://github.com/roboflow/supervision) | Model-independent detection, tracking, annotation, line and polygon zones | Keep visual overlays separate from inference. Consider its line/zone primitives when implementing counts; validate identity quality before calculating engineering metrics. |
| [Eclipse SUMO](https://github.com/eclipse-sumo/sumo) | Microscopic traffic simulation and programmatic simulation control | Future export of measured flows and turning distributions into a calibrated network/scenario. SUMO is not integrated in this UI. |

## Implemented views

| View | Data and controls |
| --- | --- |
| Operations | Selected video, frame telemetry, latency detail, model alerts, FLUID aerial map; expandable video inference, browser camera and RTSP controls. |
| Intersection map | Enlarged calibrated FLUID drone image, track positions, recent observed paths, conflict coloring and same-site sources. This is not a georeferenced satellite map. |
| Events & conflicts | FLUID reference event retrieval by clip-relative time, conflict category and TTC; CSV export; current playback session model alerts. |
| Traffic analytics | FLUID label summaries: entry directions, vehicle classes, turns, observation-period flow rate, median travel time, signal labels and conflict histogram. These summaries are not model evaluation results. |
| Recorded replay | Original source frame with recorded bbox, timestamp, track ID/epoch and latency; confidence/label/bbox controls, speed, pause, step and next model conflict. No inference is rerun during replay. |
| System & jobs | Server runtime, catalog/calibration coverage, saved run library, raw JSONL downloads and batch progress including waiting-for-device status. |

### Latency and tracking presentation

- Pipeline latency is emphasized in the KPI strip and beside the player; a sparkline contains up to 60 observed frame latency values. Display rounding does not modify the saved latency. The detail panel retains the original precision.
- Replay latency comes directly from `latency_ms.pipeline_total` in the JSONL. Playback FPS and inference throughput are separate concepts. The throughput KPI is `1000 / pipeline_total`, not a claim about live end-to-end FPS.
- `Tracking line: ON/OFF` controls short paths over the video and aerial map. Paths use the normalized center of each recorded/live bbox and corresponding ground-plane position, keyed by track ID and tracker epoch.
- Paths retain up to 30 observations / 2.5 seconds and reset after source/recording/epoch changes or replay seeks. Large coordinate jumps break the path. Tracks no longer visible are not drawn. The lines show observed motion, not a prediction or ground truth.
- These presentation changes do not repair ID switches in the existing greedy tracker. ByteTrack/BoT-SORT or another tracker should be evaluated separately if identity continuity is insufficient.

## Frontend boundaries

- `web/index.html`: semantic shell and shared view modules.
- `web/assets/dashboard.css`: dashboard layout, responsive styles and visual hierarchy.
- `web/assets/navigation.js`: URL view routing, catalog/system state and summary charts.
- `web/assets/inference.js`: existing inference/replay protocols, analysis filters and frame rendering.
- `web/assets/visualization.js`: bounded trajectory history and canvas presentation. It does not update model results.
- `web/assets/engineering.js`: Traffic Engineering diagnostics (`PCU/h`, HCM `LOS A–F`, `O-D` matrix, `SSM` severity tiers, conflict blackspot heatmap, interactive virtual counting lines, and model episode lookup).
- `web/engineering.py`: cached per-recording trajectory/episode indexer and `/api/engineering` + `/api/engineering/cordon` routes.

Navigation moves the same player/map/alert DOM modules between view slots, preserving the canvas, player state and WebSocket identity. URLs use `?view=operations|map|events|analytics|replay|system` and support browser back/forward.

Existing routes remain the data boundary: `/api/videos`, `/api/maps/{site}`, `/api/analysis`, `/api/engineering`, `/api/engineering/cordon`, `/api/recordings`, `/ws/stream` and `/ws/replay`. Assets are served under `/assets`. The frame payload adds `image_tracks` (normalized positions), `timestamp_ms` and `track_epoch` for presentation; stored JSONL bbox/latency data is unchanged. Replay also supports timeline scrubbing (`seek` / `seek_frame` / `start_frame_id`), `1.75x` conflict zone rendering, and close-up `crop_b64` alert thumbnails.

The current local server runs in `Replay only`; its connection indicator confirms the web server, not the QDC device. Recorded NPU backend labels describe historical runs. Live inference requires a server started with a valid model/runtime and, for QDC, a working device connection. The 14-video batch remains independent of dashboard navigation.

## Next implementation priorities

1. Configurable approach polygons and directional counting lines, with separate counts for motor vehicles, two-wheelers and pedestrians. Persist geometry with camera calibration and deduplicate per track.
2. Persistent model-event storage: query time, camera, category, severity and review status; open matching recorded frames and export short evidence clips.
3. Model-derived traffic summaries alongside FLUID reference summaries, with explicit source/provenance and sample coverage. Validate track IDs, timestamps and scale before estimating speed, queues, occupancy or conflict exposure.
4. Camera registry: source/site metadata, calibration, stream health and inference status; multi-camera monitoring after a per-camera resource budget is defined.
5. Georeferenced map integration once real camera/site coordinates and image-to-world transforms are available. Do not infer a street address from the dataset's internal site name.
6. Export verified flows/turn movements to SUMO for scenario comparison. Network geometry, signal timing and measured validation targets are required before presenting simulation as a traffic-engineering result.

## Validation

Run `node --test scripts/smoke_test_traffic_ui.js` for trajectory reset/bounds behavior, `node --check web/assets/*.js` individually for syntax, and Python compilation for modified server modules. Browser smoke checks cover the six views, source selection, replay pause/step/conflict navigation, library playback and latency/tracking controls. A recording-based check should compare WebSocket bbox counts, normalized positions and latency against the original JSONL for the three existing NPU sample runs.
