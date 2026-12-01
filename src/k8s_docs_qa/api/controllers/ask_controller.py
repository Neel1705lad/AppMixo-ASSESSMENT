"""Controller handling /ask question answering requests."""

import logging
from typing import Optional

from k8s_docs_qa.api.services.api_service import APIService
from k8s_docs_qa.models.request_model import AskRequest
from k8s_docs_qa.models.response_model import AskResponse

logger = logging.getLogger(__name__)


class AskController:
    """Controller orchestrating question validation and response generation."""

    def __init__(self, api_service: Optional[APIService] = None) -> None:
        self.api_service = api_service or APIService()

    async def handle_ask(self, request_payload: AskRequest) -> AskResponse:
        """Handle incoming question and return grounded answer or refusal."""
        return await self.api_service.ask(request_payload)
