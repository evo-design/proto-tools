"""DeepFRI Gene Ontology and Enzyme Commission function prediction."""

from proto_tools.tools.protein_property.deepfri.deepfri_sequence import (
    DEEPFRI_REPORT_THRESHOLD,
    DeepFRIAnnotation,
    DeepFRISequenceConfig,
    DeepFRISequenceInput,
    DeepFRISequenceOutput,
    DeepFRISequencePrediction,
    run_deepfri_sequence,
)

__all__ = [
    "DEEPFRI_REPORT_THRESHOLD",
    "DeepFRIAnnotation",
    "DeepFRISequenceConfig",
    "DeepFRISequenceInput",
    "DeepFRISequenceOutput",
    "DeepFRISequencePrediction",
    "run_deepfri_sequence",
]
