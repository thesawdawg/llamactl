# Web overview: launch metric inventory

[Wireframes](web-view-wireframes.svg) show illustrative data. The [launch plan](web-view-plan.md) defines the implementation work. Render only the data the core can supply:

| Signal | Existing source | Launch presentation and limits |
|---|---|---|
| Gateway, models, standalone sessions | [`serving.gather`](../llamactl/serving.py) | Status, uptime if known, counts and model/session rows. An empty list means none; an unavailable model list means unknown, not zero. |
| Host RAM and device memory | [`hardware.detect` / `refresh`](../llamactl/hardware.py) | Total/free in GiB and memory occupancy where valid. Show unified memory once, and distinguish physical free memory from planner reservations. GPU samples may be cached or retained when refresh fails; don't stamp retained values as fresh. |
| Serving process CPU, RSS and VRAM | [`UsageProbe` / `served_usage`](../llamactl/usage.py) | Optional serving-row detail, not host totals. Label CPU as percent of one core; first sample can be missing. Mark VRAM as measured, tuned or estimated. |
| Gateway requests and HTTP errors | [`metrics.read_recent` / `aggregate`](../llamactl/metrics.py) | Time buckets for recorded gateway traffic only; errors are HTTP status ≥400. Show zero requests only when the source is known to be available. |
| Tokens and generation speed | [`RequestRecord` / `aggregate`](../llamactl/metrics.py) | Label token totals as reported. Average generation tok/s over requests with positive timing samples, not across all requests; show unavailable for buckets with no timing samples. Do not treat standalone inference as gateway traffic. |
| Recent logs | [`RequestRecord`](../llamactl/metrics.py) | Up to eight recent gateway requests: timestamp, HTTP status and duration only. Raw gateway and standalone process logs are not sent by the overview; defer their display to the Serving milestone, where sensitive content must be excluded. |

**Not provided by the current hardware snapshot:** GPU compute utilization and host-wide CPU load. Launch charts show memory occupancy instead of labeling it GPU utilization. A later probe can add compute utilization with explicit availability and source labels.

**Refresh behavior:** Poll serving, hardware and usage on bounded schedules appropriate to each source. Distinguish a stale last good sample, an unavailable source, a known stopped/offline service, and a valid zero. Track last successful sampling per source. Leave focus and unsaved edits where they are on background refresh. Use text summaries alongside charts; the narrow layout stacks status cards first.
