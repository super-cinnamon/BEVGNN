"""
generation

CARLA data generation (spec §5): two-pass design (pass 1 physics + logs, pass 2 replay
+ rendering), scenarios, ego and traffic spawning, raw per-scene output in the format of
`ptw_risk.common.raw_format`. The `carla` package is imported lazily so that the pure
logic here can be tested without a simulator.
"""
