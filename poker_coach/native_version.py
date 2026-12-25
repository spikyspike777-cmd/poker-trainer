"""Ревизия, необходимая для полного набора функций. Без расширения остаются локальные модели."""
REQUIRED=13
def compatible():
    try:import solver_rs
    except (ImportError,OSError):return False
    return getattr(solver_rs,'SOLVER_REVISION',0)>=REQUIRED
