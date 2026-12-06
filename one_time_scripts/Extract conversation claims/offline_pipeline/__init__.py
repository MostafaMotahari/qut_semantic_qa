"""
Offline GPU Extraction Pipeline package.

Self-contained modules for:
  1. Exporting unextracted Postgres conversations + initial catalogs to compact JSON(.gz).
  2. Expanding minified exports into complete prompt JSONL templates with placeholders.
  3. Managing local temp entity/topic catalogs and rendering prompts on a remote GPU machine.
  4. Restoring remote model responses + temp entities/topics back into local Postgres DB.
"""
