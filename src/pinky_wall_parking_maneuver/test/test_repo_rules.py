"""src/pinky_wall_parking_maneuver/test/test_repo_rules.py - 저장소 코드 규칙 시험 (파일 200 줄 이하, 도구 flake8)

역할: 사용자 기본 규칙을 시험으로 지킨다. 패키지 (src/pinky_wall_parking_*) 와 도구 (tools) 의 .py / .sh 파일이 하나라도
      200 줄을 넘으면 실패하고, 패키지 flake8 시험이 보지 않는 tools 폴더를 tools/.flake8 설정으로 검사한다.
      저장소 밖 (설치된 사본) 에서 돌면 건너뜀. flake8 이 없으면 그 시험만 건너뜀.
실행: cd ~/pinky_wall_parking/src/pinky_wall_parking_maneuver && python3 -m pytest -q test/test_repo_rules.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from pathlib import Path                                                            # 파일 찾기
import subprocess                                                                   # flake8 실행
import sys                                                                          # 지금 파이썬

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest                                                                       # 건너뛰기

ROOT = Path(__file__).resolve().parents[3]                                          # 저장소 맨 위
MAX_LINES = 200                                                                     # 파일 길이 한도 (사용자 기본 규칙)


def sources():
    """Return the .py / .sh files of our packages and tools (not the pinky_pro submodule, not build output)."""
    if not (ROOT / "tools").is_dir() or not (ROOT / "src").is_dir():
        pytest.skip("not in the repository")
    dirs = sorted((ROOT / "src").glob("pinky_wall_parking_*")) + [ROOT / "tools"]
    return [f for d in dirs for f in sorted(d.rglob("*")) if f.suffix in (".py", ".sh") and "build" not in f.parts]


def test_every_file_is_200_lines_or_less():
    long = [f"{f.relative_to(ROOT)} {n}" for f in sources()
            if (n := len(f.read_text(encoding="utf-8").splitlines())) > MAX_LINES]
    assert not long, f"files over {MAX_LINES} lines: " + ", ".join(long)


def test_tools_pass_flake8():
    pytest.importorskip("flake8")
    sources()                                                                       # 저장소 밖이면 건너뜀
    run = subprocess.run([sys.executable, "-m", "flake8", "--config", str(ROOT / "tools" / ".flake8"),
                          str(ROOT / "tools")], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
