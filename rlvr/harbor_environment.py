"""Harbor Docker environment with verifiable static network isolation on Jetson.

Harbor's dynamic egress sidecar needs nftables kernel features absent on L4T.
These tasks need no networking in any phase, so Docker's network_mode=none
provides the required policy directly; never fall back to a public network.
"""

import json

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import NetworkMode


class JetsonDockerEnvironment(DockerEnvironment):
    @staticmethod
    def _requires_egress_control(*, startup_network_policy, phase_network_policies):
        if any(
            policy.network_mode != NetworkMode.NO_NETWORK
            for policy in (startup_network_policy, *phase_network_policies)
        ):
            raise ValueError("Jetson evaluation requires no-network in every phase")
        return False

    @property
    def capabilities(self):
        return super().capabilities.model_copy(update={"disable_internet": True})

    async def start(self, force_build):
        # Validate the fully merged Compose configuration before creating a
        # container, including Harbor's generated resource/mount overlays.
        effective = await self._run_docker_compose_command(["config", "--format", "json"])
        services = json.loads(effective.stdout)["services"]
        if set(services) != {"main"} or services["main"].get("network_mode") != "none":
            raise ValueError("Static Jetson Harbor environment is not network-isolated")
        await super().start(force_build)

    async def _apply_network_policy(self, network_policy):
        if network_policy.network_mode != NetworkMode.NO_NETWORK:
            raise ValueError("Cannot enable networking in this static environment")
