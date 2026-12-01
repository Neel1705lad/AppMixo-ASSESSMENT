"""Route definitions for health and readiness probes."""

from fastapi import APIRouter, Depends, status

from k8s_docs_qa.api.controllers.health_controller import HealthController
from k8s_docs_qa.models.response_model import HealthResponse, ReadyResponse

router = APIRouter(tags=["Health"])


def get_health_controller() -> HealthController:
    return HealthController()


@router.get(
    "/healthz",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
    description="Returns HTTP 200 if the FastAPI application server process is running.",
)
def get_liveness(
    controller: HealthController = Depends(get_health_controller),
) -> HealthResponse:
    return controller.handle_liveness()


@router.get(
    "/readyz",
    response_model=ReadyResponse,
    status_code=status.HTTP_200_OK,
    summary="Readiness probe",
    description="Returns HTTP 200 if the persistent vector store is reachable and inspects index state.",
)
async def get_readiness(
    controller: HealthController = Depends(get_health_controller),
) -> ReadyResponse:
    return await controller.handle_readiness()
