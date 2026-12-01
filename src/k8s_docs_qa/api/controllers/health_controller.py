"""Controller handling /healthz and /readyz health check probes."""

import logging
from typing import Optional

from k8s_docs_qa.api.services.api_service import APIService
from k8s_docs_qa.models.response_model import HealthResponse, ReadyResponse

logger = logging.getLogger(__name__)


class HealthController:
    """Controller orchestrating liveness and readiness probe checks."""

    def __init__(self, api_service: Optional[APIService] = None) -> None:
        self.api_service = api_service or APIService()

    def handle_liveness(self) -> HealthResponse:
        """Handle /healthz liveness probe."""
        return self.api_service.check_liveness()

    async def handle_readiness(self) -> ReadyResponse:
        """Handle /readyz readiness probe."""
        return await self.api_service.check_readiness()
