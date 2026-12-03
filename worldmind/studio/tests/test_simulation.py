from worldmind.studio.catalog import TASKS
from worldmind.studio.simulation import MockEnv


def test_handover_requires_the_left_arm_to_pass_the_block_to_the_right_arm():
    environment = MockEnv()
    environment.reset("handover_block", seed=42)
    observation = environment.observe()
    scene = observation.mock_scene
    assert scene is not None
    target = TASKS["handover_block"].goals[0].target
    block = scene.bodies[0].position
    left = observation.robot_state[:7]

    environment.step((*left, *block, 0.0, 0.0, 0.0, 1.0))
    environment.step((*left, *target, 0.0, 0.0, 0.0, 1.0))

    assert environment.evaluate().success is False
