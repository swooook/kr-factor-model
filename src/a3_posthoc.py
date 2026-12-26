"""최종 시험 뒤의 해석용 계산. 결과를 본 다음에 만든 것이라 채택 판단에는 쓰지 않는다."""
import json

import pandas as pd

from backtest import MONTHS_PER_YEAR, boot_sharpe_diff, sharpe
from common import Data
from config import N_UNIVERSE, RES, TEST, WORK
from experiment import EQUAL_NAME, FACTOR_NAME, MARKET_NAME
from storage import save_json

SAMSUNG, HYNIX = '005930', '000660'


def cap_weights():
    """월말마다 상위 500종목의 시가총액 비중."""
    candidates = pd.read_parquet(WORK / 'candidates.parquet')
    candidates = candidates[candidates['rank'] <= N_UNIVERSE]
    cap = candidates.pivot_table(index='basDt', columns='code', values='mrktTotAmt').fillna(0)
    return cap.div(cap.sum(axis=1), axis=0)


def cap_weighted_returns(data, weights, excluded=()):
    """시가총액 비중으로 들고 갈 때의 비용 전 월 수익률."""
    monthly = []
    for signal_day, start, end in zip(data.signal_days, data.boundaries, data.boundaries[1:]):
        weight = weights.loc[signal_day].drop(list(excluded))
        weight = weight[weight > 0]
        window = data.returns.loc[start:end].iloc[1:].reindex(columns=weight.index)
        stock_returns = (1 + window.fillna(0)).prod() - 1
        monthly.append(stock_returns @ (weight / weight.sum()))
    return pd.Series(monthly, index=data.months)


def main():
    data = Data(*TEST)
    risk_free = data.risk_free
    monthly = pd.read_csv(RES / 'final_monthly.csv', index_col=0)
    market, equal, factor, ridge = (monthly[name] for name in (MARKET_NAME, EQUAL_NAME, FACTOR_NAME, '릿지'))
    weights = cap_weights()
    result = {}

    result['삼성전자+SK하이닉스 시총 비중(상위 500 안)'] = {
        day: round(float(weights.loc[day, [SAMSUNG, HYNIX]].sum()), 3)
        for day in (data.signal_days[0], data.signal_days[-1])}

    for name, excluded in (('시총가중 500', ()), ('시총가중 500, 두 종목 제외', (SAMSUNG, HYNIX))):
        returns = cap_weighted_returns(data, weights, excluded)
        result[name] = dict(연수익률=float((1 + returns).prod() ** (MONTHS_PER_YEAR / len(returns)) - 1),
                            샤프=float(sharpe(returns, risk_free)))

    gap = (ridge - factor).sort_values()
    result['릿지-합산 월차이 상위'] = gap.tail(3).round(4).to_dict()
    rest = [month for month in monthly.index if month not in gap.index[-2:]]
    result['차이가 큰 두 달을 뺀 샤프'] = {
        name: float(sharpe(returns[rest], risk_free))
        for name, returns in (('릿지', ridge), ('합산', factor), ('시장', market))}

    result['릿지 - 시장 90% 구간'] = boot_sharpe_diff(ridge, market, risk_free)
    result['릿지 - 동일비중 90% 구간'] = boot_sharpe_diff(ridge, equal, risk_free)

    for year in ('2025', '2026'):
        in_year = monthly[monthly.index.str[:4] == year]
        total = (1 + in_year[[MARKET_NAME, EQUAL_NAME, FACTOR_NAME, '릿지', 'LightGBM']]).prod() - 1
        result[year] = total.round(3).to_dict()

    save_json(result, 'posthoc.json')
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
