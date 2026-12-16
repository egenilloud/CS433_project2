try:
    from src.model.baseline_model import BaselineModel
except ImportError:          # torch n'est pas installé dans cet environnement
    BaselineModel = None

__all__ = [
    "BaselineModel",
]