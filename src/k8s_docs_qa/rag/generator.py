"""Grounded answer generation using ChatGroq and structured output."""

import json
import logging
from pathlib import Path
import time
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import LLMError
from k8s_docs_qa.models.response_model import LLMAnswer
from k8s_docs_qa.rag.retriever import NumberedExcerpt

logger = logging.getLogger(__name__)


class GroqGenerator:
    """Manages LLM prompting, structured output enforcement, and rate-limit retries with Groq."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[object] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._llm = llm
        self._system_prompt_text = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        prompt_path = Path(__file__).parent / "prompts" / "system_prompt.md"
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        return "You are a Kubernetes documentation assistant. Answer strictly from the provided excerpts."

    def _get_llm(self):
        """Initialize ChatGroq client with API key and configuration settings."""
        if self._llm is None:
            if not self.settings.groq_api_key or not self.settings.groq_api_key.get_secret_value():
                raise LLMError("GROQ_API_KEY is not set or empty. Please set GROQ_API_KEY in your environment.")

            try:
                from langchain_groq import ChatGroq

                logger.info(f"Initializing ChatGroq with model {self.settings.llm_model}")
                self._llm = ChatGroq(
                    model=self.settings.llm_model,
                    api_key=self.settings.groq_api_key.get_secret_value(),
                    temperature=self.settings.llm_temperature,
                    timeout=self.settings.llm_timeout,
                    max_retries=self.settings.max_retries,
                )
            except Exception as e:
                raise LLMError(f"Failed to initialize ChatGroq: {e}") from e
        return self._llm

    def _format_context(self, excerpts: List[NumberedExcerpt]) -> str:
        """Format numbered excerpts for the LLM prompt."""
        formatted_blocks = []
        for exc in excerpts:
            sec = exc.document.metadata.get("section", "General")
            formatted_blocks.append(
                f"[Excerpt {exc.index}] (Section: {sec})\n{exc.document.page_content.strip()}"
            )
        return "\n\n" + "\n\n".join(formatted_blocks) + "\n\n"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_groq_with_retry(self, messages: list) -> LLMAnswer:
        llm = self._get_llm()

        # Attempt structured output first
        try:
            structured_model = llm.with_structured_output(LLMAnswer)
            res = structured_model.invoke(messages)
            if isinstance(res, LLMAnswer):
                return res
            elif isinstance(res, dict):
                return LLMAnswer(**res)
        except Exception as e:
            logger.warning(f"Direct structured output failed, attempting JSON mode fallback: {e}")

        # Fallback to direct call with JSON repair
        try:
            json_messages = messages + [
                HumanMessage(
                    content="Output ONLY valid JSON matching schema: {'answerable': bool, 'answer': str, 'used': [int]}"
                )
            ]
            response = llm.invoke(json_messages)
            content_str = response.content if hasattr(response, "content") else str(response)

            # Strip markdown code fencing if present
            clean_str = content_str.strip()
            if clean_str.startswith("```json"):
                clean_str = clean_str[7:]
            if clean_str.startswith("```"):
                clean_str = clean_str[3:]
            if clean_str.endswith("```"):
                clean_str = clean_str[:-3]

            parsed_data = json.loads(clean_str.strip())
            return LLMAnswer(**parsed_data)
        except Exception as fallback_err:
            logger.error(f"Structured output and JSON parsing both failed: {fallback_err}")
            raise LLMError(f"Failed to generate structured answer from Groq: {fallback_err}") from fallback_err

    def generate_answer(
        self,
        question: str,
        excerpts: List[NumberedExcerpt],
    ) -> LLMAnswer:
        """Generate a grounded answer or refusal using retrieved excerpts."""
        if not excerpts:
            return LLMAnswer(
                answerable=False,
                answer="No relevant documentation excerpts were found to answer this question.",
                used=[],
            )

        context_str = self._format_context(excerpts)
        user_prompt = (
            f"Context Excerpts:\n{context_str}\n\n"
            f"User Question: {question}\n\n"
            "Answer the question strictly using the provided excerpts above. "
            "Identify the excerpt indices you used in 'used'."
        )

        messages = [
            SystemMessage(content=self._system_prompt_text),
            HumanMessage(content=user_prompt),
        ]

        generation_started = time.perf_counter()
        succeeded = False
        try:
            answer = self._call_groq_with_retry(messages)
            succeeded = True
            return answer
        except Exception as e:
            logger.error(f"Exhausted retries calling Groq: {e}")
            raise LLMError(f"Groq service unavailable: {e}") from e
        finally:
            logger.info(
                "Groq generation completed",
                extra={
                    "groq_generation_duration_ms": round(
                        (time.perf_counter() - generation_started) * 1000, 2
                    ),
                    "groq_model": self.settings.llm_model,
                    "succeeded": succeeded,
                },
            )
