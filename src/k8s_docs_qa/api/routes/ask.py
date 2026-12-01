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
        200: {
            "model": AskResponse,
            "description": "A documentation-based answer or a successful refusal.",
            "content": {
                "application/json": {
                    "examples": {
                        "answered": {
                            "summary": "Question answered from Kubernetes documentation",
                            "value": {
                                "question": "What is a Kubernetes Pod?",
                                "refused": False,
                                "answer": (
                                    "A Kubernetes Pod is the smallest deployable unit in Kubernetes."
                                ),
                                "refusal_reason": None,
                                "sources": [
                                    {
                                        "url": (
                                            "https://v1-33.docs.kubernetes.io/docs/concepts/"
                                            "workloads/pods/"
                                        ),
                                        "title": "Pods",
                                        "section": "What is a Pod?",
                                        "anchor_url": (
                                            "https://v1-33.docs.kubernetes.io/docs/concepts/"
                                            "workloads/pods/#what-is-a-pod"
                                        ),
                                        "score": 0.78,
                                    }
                                ],
                            },
                        },
                        "refused": {
                            "summary": "Question not supported by the indexed documentation",
                            "value": {
                                "question": "Who is the Prime Minister of India?",
                                "refused": True,
                                "answer": None,
                                "refusal_reason": "no_relevant_content",
                                "sources": [],
                            },
                        },
                    }
                }
            },
        },
        422: {
            "model": ErrorResponse,
            "description": "Invalid question or top_k parameter.",
            "content": {
                "application/json": {
                    "example": {
                        "error": {
                            "code": "INVALID_INPUT",
                            "message": "Invalid question or top_k parameter.",
                            "request_id": "example-request-id",
                            "details": "question: Question must be at least 3 characters long.",
                        }
                    }
                }
            },
        },
        500: {
            "model": ErrorResponse,
            "description": "Unexpected internal server error.",
            "content": {
                "application/json": {
                    "example": {
                        "error": {
                            "code": "INTERNAL_SERVER_ERROR",
                            "message": "An unexpected internal error occurred.",
                            "request_id": "example-request-id",
                            "details": None,
                        }
                    }
                }
            },
        },
        502: {
            "model": ErrorResponse,
            "description": "Groq could not generate a response.",
            "content": {
                "application/json": {
                    "example": {
                        "error": {
                            "code": "LLM_GENERATION_FAILED",
                            "message": "Unable to generate an answer from the language model.",
                            "request_id": "example-request-id",
                            "details": None,
                        }
                    }
                }
            },
        },
        503: {
            "model": ErrorResponse,
            "description": "Pinecone is unavailable or the index is uninitialized.",
            "content": {
                "application/json": {
                    "example": {
                        "error": {
                            "code": "VECTOR_DATABASE_UNAVAILABLE",
                            "message": "Pinecone is unavailable or the index is not initialized.",
                            "request_id": "example-request-id",
                            "details": None,
                        }
                    }
                }
            },
        },
    },
)
async def ask_question(
    payload: AskRequest,
    controller: AskController = Depends(get_ask_controller),
) -> AskResponse:
    """Answer question using only indexed Kubernetes documentation."""
    return await controller.handle_ask(payload)
