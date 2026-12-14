try:
    from src.metrics.example import ExampleMetric
except ImportError:          # torch is not installed in this environment
    ExampleMetric = None