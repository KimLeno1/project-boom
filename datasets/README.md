# datasets/ — data (reserved)

Raw and prepared datasets, and the records of how each was produced: source,
licence, preprocessing, split and content hash.

Nothing is stored here yet. Large data does not belong in version control;
only manifests and scripts that regenerate it.

Rule for later: every training run must name an exact dataset hash, so a result
can be reproduced or invalidated honestly.
