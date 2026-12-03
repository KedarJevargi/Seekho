"""Question classification service for the three supported CBSE Class 10 topics."""

from pydantic import BaseModel

from backend.models.session_models import ExtractedQuestion, TopicType


SUPPORTED_TOPICS = frozenset(
    {
        TopicType.LINEAR_EQUATIONS,
        TopicType.QUADRATIC_EQUATIONS,
        TopicType.ARITHMETIC_PROGRESSIONS,
    }
)


class ClassificationResult(BaseModel):
    """Structured classification decision."""

    topic: TopicType
    is_supported: bool
    message: str


class ClassificationService:
    """Validates whether an extracted question belongs to the supported CBSE syllabus scope."""

    def classify(self, question: ExtractedQuestion) -> ClassificationResult:
        """Check whether the extracted question's topic is within supported scope."""
        if question.detected_topic in SUPPORTED_TOPICS:
            return ClassificationResult(
                topic=question.detected_topic,
                is_supported=True,
                message=f"Supported CBSE Class 10 topic: {question.detected_topic.value}.",
            )

        return ClassificationResult(
            topic=TopicType.UNSUPPORTED,
            is_supported=False,
            message=(
                "This question falls outside the currently supported CBSE Class 10 topics "
                "(Pair of Linear Equations in Two Variables, Quadratic Equations, and Arithmetic Progressions)."
            ),
        )
