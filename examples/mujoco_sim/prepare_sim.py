"""Enable and lift ONLY the bundled loopback MuJoCo fixture using the RUA SDK."""

import asyncio

from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)


async def prepare() -> None:
    # The unpowered plant settles onto the table under gravity. Lift it with
    # the server's guarded joint planner before entering the stricter TCP envelope.
    async with RuaClient("http://127.0.0.1:18792") as server:
        state = await server.state()
        if state.robot != "so101-skydive-simulator" or [a.arm for a in state.arms] != ["arm"]:
            raise RuntimeError("refusing to enable any other profile")
        async with server.session(record=False):
            arm = server.arm("arm")
            if (await arm.state()).mode == ArmMode.disabled and not (await arm.enable()).completed:
                raise RuntimeError("simulator refused enable")
            observed = await arm.state()
            if observed.mode != ArmMode.holding or observed.interlocks:
                raise RuntimeError("simulator is not ready")
            run = await arm.run_job(
                [
                    JobMove(
                        goal=JobJointsGoal(joints=[0.0, -0.55, 0.65, 0.75, 0.0]),
                        max_joint_speed=0.5,
                    ),
                    JobGripper(gripper_opening=1.0, max_joint_speed=1.0),
                ],
                expected_revision=observed.revision,
                purpose="Initialize the local Skydive MuJoCo fixture",
            )
            if not isinstance(run.phase, JobRunCompleted):
                raise RuntimeError(run.phase)
            tool = (await arm.state()).tool
            if tool is None:
                raise RuntimeError("no simulated tool feedback after setup")
            print("Simulated arm ready", tool.position)


if __name__ == "__main__":
    asyncio.run(prepare())
