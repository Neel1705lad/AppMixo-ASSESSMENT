"""Route definition for /ask endpoint."""

from fastapi import APIRouter, Depends, status

from k8s_docs_qa.api.controllers.ask_controller import AskController
from k8s_docs_qa.models.error_model import ErrorResponse
from k8s_docs_qa.models.request_model import AskRequest
from k8s_docs_qa.models.response_model import AskResponse

router = APIRouter(tags=["Questions"])


def get_ask_controller() -> AskController:
    return AskController()


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question about Kubernetes documentation",
    description="Retrieve relevant documentation excerpts and generate a strictly grounded answer with citations.",
    responses={
        422: {"model": ErrorResponse, "description": "Invalid question length or top_k parameter"},
        502: {"model": ErrorResponse, "description": "LLM generation failure or timeout"},
        503: {"model": ErrorResponse, "description": "Vector database unavailable or unpopulated index"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def ask_question(
    payload: AskRequest,
    controller: AskController = Depends(get_ask_controller),
) -> AskResponse:
    """Answer question using only indexed Kubernetes documentation."""
    return await controller.handle_ask(payload)
