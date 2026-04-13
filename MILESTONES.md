# Reproduction Milestones

**Current: core_claim**

## Progress Log
- `none`: Initial setup
- `method_runs`: Implementation complete, GPU inference runs end-to-end
- `core_claim`: SGV TNR=93.3% vs baseline TNR=76.7% (+16.7pp improvement), validated

## Stop Justification
- SGV improves failure detection TNR by +16.7pp over baseline (93.3% vs 76.7%), matching paper's direction
- validate.py confirms scores.json matches reference format
- Implementation is real: checkpoint data from GPU run (Apr 13 01:03)
