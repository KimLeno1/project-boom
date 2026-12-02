# core/ — runtime and infrastructure (reserved)

Planned components, none implemented yet:

- `goose-runtime` — process startup, error reporting, logging
- `goose-memory-manager` — allocation arenas and reuse above malloc
- `goose-storage` — checkpoint and dataset file formats
- `goose-scheduler` — work partitioning across processes (Goose workers are
  separate programs, not threads with shared memory)
- `goose-ffi` — shared ABI helpers and generated bindings
- `goose-hardware` — device discovery and capability reporting

The only working code in the project today is `libraries/goose-tensor`.
