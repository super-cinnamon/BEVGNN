"""
caching

Stage 2 (spec §14): run frozen perception, the tracker, matching and the graph builder over
every 10 Hz sample and cache the results. Nothing learns here. Runners for perception and
tracking are injected (adapters.py) so the orchestration is testable without the models.
"""
