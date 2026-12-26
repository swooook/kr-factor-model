# 국내 주식 팩터 모델 포트폴리오

가치·퀄리티·모멘텀·저변동성·규모 팩터로 국내 주식을 매달 50종목 고르면 비용을 빼고도 시장과 동일비중보다 나은지, 머신러닝이 단순 합산을 이기는지 확인한 개인 프로젝트다. AI를 활용해 구축했다.

**결과:** 단순 팩터 합산은 최종 시험에서 시장과 동일비중을 이기지 못해 기각했다. 릿지는 사전에 정한 머신러닝 기준(단순 합산보다 나을 것)을 통과했지만 시장을 이기지는 못했다. 최종 시험에서 시장보다 수익률은 크게 낮았고(연 21% 대 68%), 최대 낙폭은 3분의 1 수준이었으며(-16% 대 -50%), 샤프비율은 비슷했다(1.18 대 1.24). 자세한 내용은 [보고서.md](보고서.md)에 있다.

| 문서 | 내용 |
|---|---|
| [기획안.md](기획안.md) | 분석 전에 정한 규칙과 채택 기준 |
| [데이터_품질점검표.md](데이터_품질점검표.md) | 전체 수집 뒤 점검 결과 |
| [데이터_점검.md](데이터_점검.md) | 수집 전 가능성 점검 기록 |
| [보고서.md](보고서.md) | 결과와 한계 |

## 다시 실행하기

Python 3.14에서 확인했다. 아래는 PowerShell 명령이다.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # OpenDART와 공공데이터포털 키를 적는다
.venv\Scripts\python run_all.py collect   # 수집부터
.venv\Scripts\python run_all.py           # 원자료가 이미 있으면 계산만
```

`run_all.py`는 최종 시험을 다시 하지 않고, 저장된 결과가 똑같이 나오는지만 확인한다.

## 코드 구성

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 규칙 | `config.py` | 기간, 종목 수, 비용, 채택 기준 |
| 수집 | `c1_prices.py`, `c3_dart.py`, `c4_industry.py`, `c5_dividend.py` | 시세, 재무(정정 전 원본 포함), 업종, 배당. `dart.py`는 OpenDART 호출 공통 함수 |
| 가공 | `s1_panel.py` → `s2_candidates.py` → `s3_factors.py` | 수익률 행렬 → 월말 후보 종목 → 팩터 |
| 점검 | `s4_quality.py`, `a1_checks.py`, `tests/test_backtest.py` | 가격 품질, 미래 정보 시험, 백테스트 엔진 시험 |
| 평가 도구 | `backtest.py`, `common.py`, `experiment.py`, `ml.py` | 백테스트 엔진, 기간별 자료, 전략 비교, 릿지·LightGBM |
| 분석 | `m1_valid.py` → `m2_final.py` | 검증 → 최종 시험 1회 |
| 해석 | `a2_holding.py`, `a3_posthoc.py`, `r1_figures.py` | 지주회사 민감도, 사후 해석, 그림 |

파일은 `tests/`를 빼면 모두 `src/`에 있다. `storage.py`는 결과 저장 함수다.

`m2_final.py`는 규칙·코드·입력의 지문이 고정 당시와 다르거나 결과가 이미 있으면 실행을 거부한다. 최종 시험을 마친 뒤 읽기 쉽게 코드를 정리해서 지금 코드의 지문은 `results/final_lock.json`과 다르다. 계산 규칙은 바꾸지 않았고, 정리 전후의 결과 파일이 모두 같은 것을 확인했다.

원자료(`data/`)와 키(`.env`)는 저장소에 올리지 않는다. 출처: 금융위원회(공공데이터포털), 금융감독원 OpenDART.
