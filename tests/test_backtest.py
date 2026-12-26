"""손으로 답을 계산할 수 있는 작은 자료로 백테스트 엔진을 확인한다.

실행: python tests/test_backtest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
import pandas as pd

from backtest import period_returns, simulate
from config import COMMISSION, SLIPPAGE, tax_rate

DAYS = ['20210201', '20210202', '20210203', '20210204', '20210205']
FEE = COMMISSION + SLIPPAGE
TAX = .0023                      # 2021년 매도 세율


def frame(columns):
    return pd.DataFrame(columns, index=DAYS, dtype=float)


ALWAYS_TRADED = frame({'A': [1] * 5, 'B': [1] * 5})
FLAT = frame({'A': [0] * 5, 'B': [0] * 5})


def assert_close(actual, expected, tolerance=1e-9):
    assert abs(actual - expected) < tolerance, f'{actual} != {expected}'


def test_no_return_on_trade_day():
    """매매일 종가에 사므로 그날의 수익률은 받지 않는다."""
    returns = frame({'A': [0, .5, .1, 0, 0], 'B': [0, .5, -.1, 0, .2]})
    nav, _ = simulate({DAYS[1]: ['A', 'B']}, returns, ALWAYS_TRADED, DAYS[4], costs=False)
    assert_close(nav[DAYS[1]], 1)
    assert_close(nav[DAYS[2]], 1)
    assert_close(nav[DAYS[4]], .55 + .45 * 1.2)


def test_buying_cost():
    nav, _ = simulate({DAYS[1]: ['A']}, FLAT, ALWAYS_TRADED, DAYS[4])
    assert_close(nav[DAYS[4]], 1 / (1 + FEE), 1e-8)


def test_selling_tax():
    """전부 바꾸면 팔 때 수수료와 세금, 살 때 수수료를 낸다."""
    nav, log = simulate({DAYS[1]: ['A'], DAYS[3]: ['B']}, FLAT, ALWAYS_TRADED, DAYS[4])
    assert_close(nav[DAYS[4]], (1 / (1 + FEE)) * (1 - FEE - TAX) / (1 + FEE), 1e-7)
    assert_close(log.turnover[1], 1, .01)


def test_halted_stock_is_kept():
    """거래정지 종목은 팔리지 않고, 새 종목은 남은 돈으로만 산다."""
    volumes = ALWAYS_TRADED.copy()
    volumes.loc[DAYS[3], 'A'] = 0
    returns = frame({'A': [0, 0, 0, 0, .1], 'B': [0, 0, 0, 0, .9]})
    nav, log = simulate({DAYS[1]: ['A'], DAYS[3]: ['B']}, returns, volumes, DAYS[4], costs=False)
    assert_close(nav[DAYS[4]], 1.1)
    assert log.locked[1] == 1


def test_delisting_loss_is_counted():
    """마지막 거래 가격(-90%)까지 손실이 들어가고, 그 뒤에는 현금이 된다."""
    volumes = ALWAYS_TRADED.copy()
    volumes.loc[DAYS[3]:, 'A'] = np.nan
    returns = frame({'A': [0, 0, -.9, np.nan, np.nan], 'B': [0] * 5})
    nav, _ = simulate({DAYS[1]: ['A', 'B']}, returns, volumes, DAYS[4], costs=False)
    assert_close(nav[DAYS[4]], .55)


def test_tax_rate_by_year():
    assert tax_rate('20221229') == .0023
    assert tax_rate('20230102') == .0020
    assert tax_rate('20250102') == .0015
    assert tax_rate('20260102') == .0020


def test_cost_belongs_to_its_month():
    """월 수익률에는 그 달 첫 매매의 비용이 들어간다."""
    nav, log = simulate({DAYS[1]: ['A'], DAYS[3]: ['B']}, FLAT, ALWAYS_TRADED, DAYS[4])
    monthly = period_returns(nav, log, [DAYS[1], DAYS[3], DAYS[4]])
    assert_close(monthly.iloc[0], 1 / (1 + FEE) - 1, 1e-7)
    assert_close(monthly.iloc[1], (1 - FEE - TAX) / (1 + FEE) - 1, 1e-7)


if __name__ == '__main__':
    tests = [function for name, function in list(globals().items()) if name.startswith('test_')]
    for test in tests:
        test()
    print(f'엔진 시험 {len(tests)}개 통과')
