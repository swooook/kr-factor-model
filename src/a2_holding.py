"""민감도: 일반 지주회사를 투자 범위에 넣었을 때. 검증 구간만 보고, 규칙을 고르는 데 쓰지 않는다.

기본 자료와 섞이지 않도록 다른 폴더에서 돌린다(PowerShell):
  mkdir data/work_hold
  copy data/work/company.parquet, data/work/ret.parquet, data/work/vol.parquet data/work_hold/
  $env:KRFM_WORK = 'work_hold'; $env:KRFM_HOLDING = '1'
  s2_candidates → c3_dart → c5_dividend → s3_factors → a2_holding 순으로 실행
s3_factors가 results/qc_universe.csv도 덮어쓰므로, 끝나면 두 환경 변수를 지우고 run_all.py를 다시 돌린다.
"""
import sys

import pandas as pd

from common import Data
from config import INCLUDE_HOLDING, VALID, WORK
from experiment import EQUAL_NAME, FACTOR_NAME, Experiment, show
from storage import save_csv


def main():
    if not INCLUDE_HOLDING:
        sys.exit('환경 변수 KRFM_WORK와 KRFM_HOLDING을 먼저 설정하세요.')
    data = Data(*VALID)
    experiment = Experiment(data)
    experiment.add(f'{EQUAL_NAME} (지주회사 포함)', data.universe())
    experiment.add(f'{FACTOR_NAME} (지주회사 포함)', data.top())
    save_csv(experiment.summary(), 'valid_holding.csv')
    show(experiment.summary())

    industry = pd.read_parquet(WORK / 'company.parquet').set_index('code').induty_code
    held = pd.Series([code for codes in data.top().values() for code in codes])
    is_holding = held.map(industry).fillna('').str.startswith('64992')
    print('편입 종목 중 지주회사 비율', round(is_holding.mean(), 3))


if __name__ == '__main__':
    main()
