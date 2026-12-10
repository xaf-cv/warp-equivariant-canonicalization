from .config import WECConfig

__all__ = ["WECConfig", "WEC", "WECGenerator", "MatchResult", "Matcher"]


def __getattr__(name):
    if name in {"WEC", "WECGenerator", "MatchResult"}:
        from . import model

        return getattr(model, name)
    if name == "Matcher":
        from .matcher import Matcher

        return Matcher
    raise AttributeError(name)
