# Mission Control dashboard design

The dashboard is a local research interface over the same ns-3 packet simulator used by command-line runs. Its globe, topology, queues, route highlights and QoS measurements are populated from actual simulation telemetry. Preview geometry is explicitly separate from packet simulation.

The application keeps the constellation view and metrics central while supporting scenario design, simulation launch, live progress/pause/cancel, replay and policy comparison. Desktop and mobile layouts, locally bundled Earth textures/fonts and a browser-friendly flat-map fallback are retained.

The policy panel exposes six conventional routing algorithms, trained Linear Q and AM-DDQN. AM-DDQN action and split diagnostics are shown only when they are present in a live policy observation. Historical comparison artifacts remain outside the live run feed.

The active API and worker are `dashboard/server.py` and `dashboard/worker.py`; React components live under `web/src`. Use the setup and verification notes in [GUIDE.md](GUIDE.md) and [the project README](../../README.md).
