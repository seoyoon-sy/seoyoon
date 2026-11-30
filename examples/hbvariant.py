"""2D / 3D 계산 전환 (CLAUDE.md 8.82). 환경 변수 HB_VARIANT=3d 이면
  - 솔버: Solver3D(nz = 모델 깊이 / 50 mm, VOLTRA 와 같은 z 칸, vf_min 1e-4 = VOLTRA vwfc), 출력 노드만 저장
  - 경계조건: 확산일사 장애물 차단 켬
  - 산출물 경로: results/... -> results/3d/..., voltra_results/.../_cmp.pkl -> results/3d/cache/...
기본(2d)은 이전과 완전히 같다(Solver, 차단 끔, 원래 경로)."""
import os
from hbcalc import Boundary, Solver

VARIANT = os.environ.get("HB_VARIANT", "2d").lower()
IS3D = VARIANT == "3d"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _S3:
    """Solver3D 를 Solver 처럼 쓰기 위한 얇은 감싸기 (run 은 출력 노드만 저장)."""
    def __init__(self, model):
        from hbcalc.solver3d import Solver3D
        nz = max(2, int(round(model.zt / 0.05)))
        self._s = Solver3D(model, nz=nz)

    def run(self, bc, nsteps=None, **kw):
        kw.setdefault("store", "outputs")
        return self._s.run(bc, nsteps=nsteps, **kw)

    def __getattr__(self, a):
        return getattr(self._s, a)


def solver(model, **kw):
    if IS3D:
        return _S3(model)
    return Solver(model, **kw)


def bc(*files, **kw):
    if IS3D:
        kw.setdefault("diffuse_obstruction", True)
    return Boundary.from_voltra_files(*files, **kw)


def out(*parts):
    """results/ 아래 산출물 경로. 3d 이면 results/3d/ 아래."""
    p = os.path.join(ROOT, "results", "3d", *parts) if IS3D else os.path.join(ROOT, "results", *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def cache(default_path, name):
    """voltra_results 등에 두던 중간 pkl. 3d 이면 results/3d/cache/{name}."""
    return out("cache", name) if IS3D else default_path


SHIFTS = (0.0,) if IS3D else (0.0, -0.25)
LABEL = "3D (z 50 mm x 20, 확산일사 차단, 형상계수 버리기 1e-4)" if IS3D else "2D"
