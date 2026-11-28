# Warehouse A integration test — 27 November 2026

- Workspace: Group22-integration
- Setup: Gazebo, live SLAM, frontier explorer and Nav2 with Regulated Pure Pursuit
- Random hazards: disabled
- Build: all 5 packages finished
- Smoke test: 1/1 frontier goals reached
- First three-goal run: aborted on goal 1 because the planner did not acknowledge the ComputePathToPose request before the timeout
- Retry with RViz closed: 3/3 frontier goals reached
- Scope: navigation integration verified in Warehouse A. Hazard response still to be tested.
Thermal advisory test, dev_centred — Valid direct-approach run. All three policy entries scored timely_carry_in. All 24 positive frames in the scoring window matched direction estimates, with a median source-to-decision time of 70 ms. The initial attempt timed out during approach. The retry completed after increasing the driver’s wall-clock allowance.

WAREHOUSE_A_TEST.md:
Synthetic thermal advisory test: With the thermal stop enabled, an injected advisory cancelled an active frontier goal and ended the exploration run. The Gazebo log referenced a buffer model, so repeat the live sensor test from a clean Group22-integration launch.