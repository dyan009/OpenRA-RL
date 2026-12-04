"""Async gRPC client for a real-time OpenRA multi-agent match.

The match clock lives in the engine. This client only submits actions and
long-polls for observations; it never drives the game clock itself.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import grpc

from openra_env.generated import rl_bridge_pb2 as pb

logger = logging.getLogger(__name__)


class MatchClient:
    """Thin async wrapper over the RLBridge match RPCs."""

    def __init__(self, address: str = "127.0.0.1:9999"):
        self.address = address
        self._channel: Optional[grpc.aio.Channel] = None

    async def connect(self) -> None:
        if self._channel is not None:
            return
        self._channel = grpc.aio.insecure_channel(
            self.address,
            options=[
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ("grpc.max_send_message_length", 16 * 1024 * 1024),
                ("grpc.keepalive_time_ms", 10000),
                ("grpc.keepalive_timeout_ms", 5000),
            ],
        )

    def _rpc(self, name: str, request_type: Any, response_type: Any):
        if self._channel is None:
            raise RuntimeError("MatchClient.connect() has not been called")
        return self._channel.unary_unary(
            f"/openra.rl.RLBridge/{name}",
            request_serializer=request_type.SerializeToString,
            response_deserializer=response_type.FromString,
        )

    async def create_match(
        self,
        map_name: str,
        bots: str,
        seed: int = 0,
        *,
        real_time: bool = True,
        ticks_per_second: int = 25,
        observation_interval: int = 5,
        max_ticks: int = 0,
        fair_observation: bool = True,
        reveal_spawns: bool = False,
        player_ids: Optional[list[str]] = None,
        timeout_s: float = 180.0,
    ) -> pb.CreateSessionResponse:
        await self.connect()
        req = pb.CreateSessionRequest(
            map_name=map_name,
            bots=bots,
            seed=seed,
            match=pb.MatchConfig(
                real_time=real_time,
                ticks_per_second=ticks_per_second,
                observation_interval=observation_interval,
                max_ticks=max_ticks,
                fair_observation=fair_observation,
                player_ids=player_ids or [],
                reveal_spawns=reveal_spawns,
            ),
        )
        resp = await self._rpc("CreateSession", pb.CreateSessionRequest, pb.CreateSessionResponse)(
            req, timeout=timeout_s
        )
        logger.info(
            "Created match %s on %s: players=%s",
            resp.session_id,
            map_name,
            [(p.player_id, p.slot) for p in resp.players],
        )
        return resp

    async def get_match_state(self, session_id: str, timeout_s: float = 30.0) -> pb.MatchStateResponse:
        await self.connect()
        return await self._rpc("GetMatchState", pb.MatchStateRequest, pb.MatchStateResponse)(
            pb.MatchStateRequest(session_id=session_id), timeout=timeout_s
        )

    async def get_observation(
        self,
        session_id: str,
        player_id: str,
        known_tick: int = -1,
        timeout_ms: int = 30000,
        rpc_timeout_s: float = 60.0,
    ) -> pb.MatchObservationResponse:
        await self.connect()
        return await self._rpc(
            "GetMatchObservation", pb.MatchObservationRequest, pb.MatchObservationResponse
        )(
            pb.MatchObservationRequest(
                session_id=session_id,
                player_id=player_id,
                known_tick=known_tick,
                timeout_ms=timeout_ms,
            ),
            timeout=rpc_timeout_s,
        )

    async def submit_actions(
        self,
        session_id: str,
        player_id: str,
        commands: list[dict],
        request_id: str,
        expected_tick: int,
        timeout_s: float = 30.0,
    ) -> pb.SubmitMatchActionsResponse:
        from openra_env.server.bridge_client import commands_to_proto

        await self.connect()
        proto_commands = list(commands_to_proto(commands).commands)
        req = pb.SubmitMatchActionsRequest(
            session_id=session_id,
            player_id=player_id,
            request_id=request_id,
            expected_tick=max(0, int(expected_tick)),
            commands=proto_commands,
        )
        return await self._rpc(
            "SubmitMatchActions", pb.SubmitMatchActionsRequest, pb.SubmitMatchActionsResponse
        )(req, timeout=timeout_s)

    async def get_receipts(
        self,
        session_id: str,
        player_id: str,
        after_sequence: int = 0,
        timeout_s: float = 30.0,
    ) -> pb.GetMatchReceiptsResponse:
        await self.connect()
        return await self._rpc(
            "GetMatchReceipts", pb.GetMatchReceiptsRequest, pb.GetMatchReceiptsResponse
        )(
            pb.GetMatchReceiptsRequest(
                session_id=session_id,
                player_id=player_id,
                after_sequence=after_sequence,
            ),
            timeout=timeout_s,
        )

    async def advance_match(
        self,
        session_id: str,
        request_id: str,
        ticks: int,
        expected_tick: int,
        timeout_s: float = 120.0,
    ) -> pb.AdvanceMatchResponse:
        await self.connect()
        return await self._rpc(
            "AdvanceMatch", pb.AdvanceMatchRequest, pb.AdvanceMatchResponse
        )(
            pb.AdvanceMatchRequest(
                session_id=session_id,
                request_id=request_id,
                ticks=ticks,
                expected_tick=expected_tick,
            ),
            timeout=timeout_s,
        )

    async def get_state_checkpoint(
        self, session_id: str, timeout_s: float = 30.0
    ) -> pb.StateCheckpointResponse:
        await self.connect()
        return await self._rpc(
            "GetStateCheckpoint", pb.StateCheckpointRequest, pb.StateCheckpointResponse
        )(pb.StateCheckpointRequest(session_id=session_id), timeout=timeout_s)

    async def abort_match(
        self, session_id: str, reason: str = "aborted", timeout_s: float = 30.0
    ) -> pb.AbortMatchResponse:
        await self.connect()
        return await self._rpc("AbortMatch", pb.AbortMatchRequest, pb.AbortMatchResponse)(
            pb.AbortMatchRequest(session_id=session_id, reason=reason), timeout=timeout_s
        )

    async def destroy_match(self, session_id: str, timeout_s: float = 30.0) -> None:
        await self.connect()
        await self._rpc("DestroySession", pb.DestroySessionRequest, pb.DestroySessionResponse)(
            pb.DestroySessionRequest(session_id=session_id), timeout=timeout_s
        )

    async def close(self) -> None:
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
