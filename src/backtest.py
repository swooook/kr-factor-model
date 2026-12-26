"""백테스트 엔진. 신호 다음 거래일 종가에 매매하고, 매일 평가한다.

- 거래정지(거래량 0) 종목은 사지도 팔지도 못하고 그대로 들고 간다.
- 자료가 끝난(상장폐지·합병) 종목은 마지막 거래 가격으로 현금이 된다.
- 비용은 수수료와 슬리피지(사고팔 때 모두), 증권거래세(팔 때)다.
"""
import numpy as np
import pandas as pd

from config import COMMISSION, SEED, SLIPPAGE, tax_rate

MONTHS_PER_YEAR = 12


def rebalance(holdings, cash, wanted, tradable, fee, tax):
    """원하는 종목을 같은 금액씩 보유하도록 바꾼다. 결과: 새 보유액, 새 현금, 거래 내역."""
    total = holdings.sum() + cash
    locked = (holdings > 0) & ~tradable
    buyable = wanted & tradable
    available = total - holdings[locked].sum()

    # 비용을 낸 뒤의 금액으로 나눠야 하는데 비용은 매매액에 달려 있으므로, 몇 번 반복해 맞춘다
    cost = 0.0
    for _ in range(5):
        target = np.where(locked, holdings, 0.0)
        target[buyable] = (available - cost) / max(buyable.sum(), 1)
        change = target - holdings
        bought = change[change > 0].sum()
        sold = -change[change < 0].sum()
        cost = bought * fee + sold * (fee + tax)

    new_cash = 0.0 if buyable.any() else available - cost
    record = dict(
        n=int(buyable.sum()),
        locked=int(locked.sum()),
        unbought=int((wanted & ~tradable).sum()),
        turnover=np.abs(change).sum() / 2 / total,
        cost=cost / total,
    )
    return target, new_cash, record


def last_data_row(volume):
    """종목마다 자료가 있는 마지막 날의 위치."""
    has_data = ~np.isnan(volume)
    return len(volume) - 1 - np.argmax(has_data[::-1], axis=0)


def simulate(targets, returns, volumes, end, slip=SLIPPAGE, costs=True):
    """targets는 {매매일: 종목 목록}, returns는 배당을 포함한 일별 수익률이다.

    결과: 일별 순자산(첫 매매 직전 = 1), 매매일별 기록.
    """
    position = {code: i for i, code in enumerate(returns.columns)}
    days = list(returns.index)
    daily_returns, daily_volumes = np.nan_to_num(returns.values), volumes.values
    last_row = last_data_row(daily_volumes)
    fee = COMMISSION + slip if costs else 0.0

    first_day = min(targets)
    first_row = days.index(first_day)
    holdings, cash = np.zeros(len(position)), 1.0
    nav, records = {days[first_row - 1]: 1.0}, []

    for row in range(first_row, days.index(end) + 1):
        day = days[row]
        holdings *= 1 + daily_returns[row]

        delisted = (last_row < row) & (holdings > 0)
        cash += holdings[delisted].sum()
        holdings[delisted] = 0

        if day in targets:
            wanted = np.zeros(len(position), bool)
            wanted[[position[code] for code in targets[day] if code in position]] = True
            tax = tax_rate(day) if costs else 0.0
            holdings, cash, record = rebalance(holdings, cash, wanted, daily_volumes[row] > 0, fee, tax)
            records.append(dict(day=day, **record))
        nav[day] = holdings.sum() + cash
    return pd.Series(nav), pd.DataFrame(records)


def period_returns(nav, log, trade_days):
    """매매일에서 다음 매매일까지의 수익률. 이름은 시작 매매일의 달이다.

    매매 직전 순자산끼리 비교하므로, 각 달의 수익률에 그 달 첫 매매의 비용이 들어간다.
    """
    cost = log.set_index('day').cost.reindex(trade_days).fillna(0)
    before_trade = (nav.reindex(trade_days) / (1 - cost)).values
    months = [f'{day[:4]}-{day[4:6]}' for day in trade_days[:-1]]
    return pd.Series(before_trade[1:] / before_trade[:-1] - 1, index=months)


def sharpe(monthly, risk_free):
    excess = monthly - risk_free.reindex(monthly.index)
    return excess.mean() / excess.std() * MONTHS_PER_YEAR ** .5


def stats(monthly, risk_free, nav=None, log=None):
    result = dict(
        개월=len(monthly),
        연수익률=(1 + monthly).prod() ** (MONTHS_PER_YEAR / len(monthly)) - 1,
        변동성=monthly.std() * MONTHS_PER_YEAR ** .5,
        샤프=sharpe(monthly, risk_free),
    )
    if nav is not None:
        result['최대낙폭'] = (nav / nav.cummax() - 1).min()
    if log is not None:                                    # 처음 사들이는 매매는 빼고 평균한다
        result['월회전율'] = log.turnover.iloc[1:].mean()
        result['연비용'] = log.cost.iloc[1:].mean() * MONTHS_PER_YEAR
    return result


def boot_sharpe_diff(a, b, risk_free, n=5000, block=3, seed=SEED):
    """이동 블록 부트스트랩으로 구한 샤프비율 차이(a - b).

    결과: 90% 구간의 아래 끝, 위 끝, 차이가 0보다 큰 비율.
    """
    rng = np.random.default_rng(seed)
    risk_free = risk_free.reindex(a.index)
    excess = np.column_stack([a - risk_free, b - risk_free])
    n_months = len(excess)
    n_blocks = -(-n_months // block)

    starts = rng.integers(0, n_months - block + 1, (n, n_blocks))
    picked = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :n_months]
    samples = excess[picked]
    ratios = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * MONTHS_PER_YEAR ** .5
    difference = ratios[:, 0] - ratios[:, 1]
    return (float(np.quantile(difference, .05)), float(np.quantile(difference, .95)),
            float((difference > 0).mean()))
