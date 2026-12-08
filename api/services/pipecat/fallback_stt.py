"""Switch STT providers on the primary's first unrecoverable error.

Pipecat's ``ServiceSwitcher`` routes each frame to the active service.
``ServiceSwitcherStrategyFailover`` only moves after ``is_usable`` is already
false, which a websocket reaches only after three reconnects. This strategy
stops those reconnects and moves on the first connection error instead.
Audio the primary missed is not replayed, and the backup stays active until
the call ends.
"""

from __future__ import annotations

import asyncio
import contextvars

from loguru import logger

from api.errors.failure import (
    ErrorSource,
    annotate_failure_metadata,
    failure_metadata_for_processor,
)
from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame, Frame
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategy
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.assemblyai.stt import AssemblyAISTTService

_CONNECTION_MARKERS = (
    "connection error",
    "connection closed",
    "error receiving messages",
    "reconnection",
    "failed to reconnect",
    "websocket",
)


def _connection_failure(error: ErrorFrame) -> bool:
    if isinstance(error.exception, (ConnectionError, TimeoutError, OSError)):
        return True
    text = (error.error or "").lower()
    return any(marker in text for marker in _CONNECTION_MARKERS)


def _assemblyai_rejection(error: ErrorFrame) -> bool:
    return isinstance(error.processor, AssemblyAISTTService) and error.error.endswith(
        "Unknown message type: Error"
    )


def _stop_primary_reconnects(primary: FrameProcessor) -> None:
    """Make the next connection failure terminal, without replaying audio.

    ``WebsocketService`` would otherwise try three times, 4-10s apart.
    ``STTService._reconnect`` would buffer audio and replay it after a new
    socket. Neither is what a failover call should do.

    A reconnect the primary asks for in ``_update_settings`` (Soniox applies the
    per-call speech terms that way) is on purpose and still runs, now or after
    the caller stops speaking, but not once the primary was abandoned
    (``_disconnecting`` is set by ``_prepare_switch``): a reconnect then would
    open a second, unread and billed stream.
    """
    if hasattr(primary, "_reconnect_on_error"):
        primary._reconnect_on_error = False
    settings_reconnect = False
    reconnect = getattr(primary, "_reconnect", None)
    update_settings = getattr(primary, "_update_settings", None)

    async def _fail_instead_of_reconnecting():
        nonlocal settings_reconnect
        if settings_reconnect and not getattr(primary, "_disconnecting", False):
            settings_reconnect = False
            return await reconnect()
        buffer = getattr(primary, "_reconnect_audio_buffer", None)
        if buffer is not None:
            buffer.clear()
        if hasattr(primary, "_reconnecting"):
            primary._reconnecting = False
        if hasattr(primary, "_need_reconnect"):
            primary._need_reconnect = False
        await primary.push_error(
            f"{primary} connection closed",
            exception=ConnectionError("STT fallback stopped reconnect"),
        )

    if reconnect:
        primary._reconnect = _fail_instead_of_reconnecting

    async def _update_settings(delta):
        nonlocal settings_reconnect
        settings_reconnect = True
        try:
            return await update_settings(delta)
        finally:
            # Still set only when the reconnect waits for the caller to finish.
            settings_reconnect = getattr(primary, "_need_reconnect", False)

    if reconnect and update_settings:
        primary._update_settings = _update_settings

    # Deepgram retries in a separate connection task and ignores the generic
    # reconnect controls. Cancel that task only after its error frame has made
    # it through the switcher, so failover handling can finish first.
    push_error = primary.push_error

    async def _push_error_and_stop_connection_loop(*args, **kwargs):
        await push_error(*args, **kwargs)
        connection_task = getattr(primary, "_connection_task", None)
        if connection_task is asyncio.current_task() and not primary.is_usable:
            connection_task.cancel()

    if hasattr(primary, "_connection_task"):
        primary.push_error = _push_error_and_stop_connection_loop


class _SwitchOnFirstUnrecoverableError(ServiceSwitcherStrategy):
    """One switch, on the first connection error, for the rest of the call."""

    def __init__(self, services: list[FrameProcessor]):
        super().__init__(services)
        self._switched = False
        self.prepare_switch = None
        self.complete_switch = None
        self.visit_over = None
        self.backup_unavailable = None

    async def handle_error(self, error: ErrorFrame) -> FrameProcessor | None:
        if self._switched or (self.visit_over and self.visit_over()):
            return None
        primary, backup = self.services
        if self.active_service is not primary or error.processor is not primary:
            return None
        # A still-usable service's ordinary error is left alone. A connection
        # failure, or a service that has already given up, is the failover.
        if primary.is_usable and not (
            _connection_failure(error) or _assemblyai_rejection(error)
        ):
            return None
        if not backup.is_usable:
            if self.backup_unavailable:
                self.backup_unavailable()
            return None
        self._switched = True
        try:
            if self.prepare_switch:
                await self.prepare_switch(error)
            switched = await self._set_active_if_available(backup)
            if not switched:
                self._switched = False
                return None
            if self.complete_switch:
                await self.complete_switch(error)
            return switched
        except BaseException:
            self._switched = False
            raise


class FallbackSTTService(ServiceSwitcher[_SwitchOnFirstUnrecoverableError]):
    def __init__(self, primary: FrameProcessor, backup: FrameProcessor):
        super().__init__(
            services=[primary, backup],
            strategy_type=_SwitchOnFirstUnrecoverableError,
        )
        self.primary = primary
        self.backup = backup
        self._visit_ending = False
        self._campaign_handler_registered = False
        self._fallback_metrics: dict[str, int] = {"switched": 0}
        self._backup_unavailable_logged = False
        self.on_switched = None
        # Registered on the task that pushes the primary's error. The run and
        # organization live in this construction-time context.
        self._run_context = contextvars.copy_context()
        self.strategy.prepare_switch = self._prepare_switch
        self.strategy.complete_switch = self._complete_switch
        self.strategy.visit_over = lambda: self._visit_ending
        self.strategy.backup_unavailable = self._count_backup_unavailable
        _stop_primary_reconnects(primary)

        primary_metadata = failure_metadata_for_processor(primary)
        annotate_failure_metadata(
            self,
            source=primary_metadata.source,
            provider=primary_metadata.provider,
            error_owner=primary_metadata.error_owner,
        )

    @property
    def fallback_metrics(self) -> dict:
        return dict(self._fallback_metrics)

    def _count_backup_unavailable(self) -> None:
        if not self._backup_unavailable_logged:
            self._backup_unavailable_logged = True
            self._fallback_metrics["backup_unavailable"] = 1

    async def _prepare_switch(self, _error: ErrorFrame) -> None:
        buffer = getattr(self.primary, "_reconnect_audio_buffer", None)
        if buffer is not None:
            buffer.clear()
        if hasattr(self.primary, "_reconnecting"):
            self.primary._reconnecting = False
        if hasattr(self.primary, "_disconnecting"):
            self.primary._disconnecting = True
        await self.primary.set_usable(False)

    def _register_backup_campaign_handler(self) -> None:
        if self._campaign_handler_registered:
            return
        from api.services.campaign.circuit_breaker import (
            register_campaign_provider_error_handler,
        )

        metadata = failure_metadata_for_processor(self.backup)
        self._run_context.run(
            register_campaign_provider_error_handler,
            self.backup,
            provider=metadata.provider,
            source=metadata.source or ErrorSource.STT,
        )
        self._campaign_handler_registered = True

    async def _complete_switch(self, error: ErrorFrame) -> None:
        self._fallback_metrics["switched"] += 1
        logger.warning(
            f"STT fallback: {self.primary.name} failed ({error.error}); "
            f"continuing on {self.backup.name}"
        )
        self._register_backup_campaign_handler()
        if self.on_switched:
            await self.on_switched()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (EndFrame, CancelFrame)):
            self._visit_ending = True
        await super().process_frame(frame, direction)
