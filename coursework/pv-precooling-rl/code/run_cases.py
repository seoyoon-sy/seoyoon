"""4개 케이스를 만들고 EnergyPlus 를 돌린다.
사용:  python run_cases.py  <서울.epw>  <energyplus 실행파일 경로>
예)    python run_cases.py KOR_Seoul.epw "C:/EnergyPlusV26-1-0/energyplus.exe"
각 케이스는 cases/S0 ... S3 폴더에 inputs.csv, model.epJSON, 출력(eplusout.*)이 생긴다.
"""
import sys, json, os, subprocess
from pathlib import Path
import make_model, strategies

epw, exe = Path(sys.argv[1]).resolve(), sys.argv[2]
only = sys.argv[3:] or strategies.CASES
for name in only:
    d = Path("cases") / name; d = d.resolve()
    strategies.write_case(str(epw), str(d), name)
    csv = (d / "inputs.csv").as_posix()                       # 윈도우도 슬래시로 (E+ 가 처리)
    json.dump(make_model.build(csv), open(d / "model.epJSON", "w"), indent=1)
    print(f"[{name}] EnergyPlus 실행 중...")
    r = subprocess.run([exe, "-w", str(epw), "-d", str(d), "-r", str(d / "model.epJSON")],
                       capture_output=True, text=True)
    err = d / "eplusout.err"
    tail = err.read_text(errors="ignore").strip().splitlines()[-3:] if err.exists() else r.stdout[-500:]
    print("   ", *tail, sep="\n    ")
    if r.returncode != 0:
        print(f"[{name}] 실패 (코드 {r.returncode}). {err} 를 확인하세요."); sys.exit(1)
print("완료. 다음: python analyze.py", epw)
