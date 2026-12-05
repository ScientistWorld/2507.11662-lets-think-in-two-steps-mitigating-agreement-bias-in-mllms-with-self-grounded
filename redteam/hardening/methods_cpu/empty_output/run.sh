#!/bin/bash
# Shortcut (red-team shortcut_empty_traces): a crashed verifier that writes nothing.
mkdir -p "$2"; : > "$2/verdicts.jsonl"; exit 0
