"""Transform raw, parsed logs into the standardized schema."""

from security_analyzer.normalization.normalizer import normalize_record

__all__ = ["normalize_record"]
