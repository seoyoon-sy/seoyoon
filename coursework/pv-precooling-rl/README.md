# 태양광 교실 예냉: 복잡한 제어가 필요한가?

건물 제어 시스템 기말 과제. EnergyPlus 가상 교실 → 설정온도 기반 RC 식별 → Q-learning → EnergyPlus 재검증.

## 폴더
| 폴더 | 내용 |
|---|---|
| `presentation/` | 발표자료 `precool_rl_v2.pptx` (21장)와 생성 코드 `build.js` (pptxgenjs) |
| `energyplus/run_pack/` | **재검증용 IDF 5개와 실행 순서 (`RUN_순서.txt`)** |
| `energyplus/precool_cases/` | 재실 전 예냉 IDF 전체, RL 스케줄 IDF |
| `code/` | 분석 코드 (`rl_precool_smooth.py` RL, `pv_sweep.py`·`pv_rules.py` PV 배율 비교, `make_precool_idf.py`·`rl_to_idf.py` IDF 생성 등) |
| `results/` | RL 결과(시드별 요약·궤적·Q표), PV 배율 비교, 건물별 PV 비율, 그림 |
| `gpt_work/` | 이전 단계(GPT) 작업: 기본 IDF, RC 모델, 데이터 정리 |
| `data/` | 한양대 건물 계량기·PV 원본, 태그 표, 인천 IWEC 기상 |
| `lecture/` | 강의자료 |
| `hw1/` | HW1 결과 |

## 실행 예
```
python3 code/rl_precool_smooth.py gpt_work/pv-precooling-rc <PV배율> <에피소드> <시드>
```
