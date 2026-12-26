"""평가에 공통으로 쓰는 자료 묶음.

정한 보유 기간 뒤의 수익률은 읽는 즉시 잘라 낸다. 검증 중에 최종 시험 구간을 실수로 보지 않기 위해서다.
"""
import pandas as pd

from backtest import period_returns, simulate
from config import CASH, FIRST_SIGNAL, MARKET, N_HOLD, RAW, WORK
from s1_panel import month_ends


def to_month(day):
    return f'{day[:4]}-{day[4:6]}'


class Data:
    """보유 월 first~last('YYYY-MM')의 평가 자료.

    signal_days: 신호를 계산하는 월말
    trade_days:  신호 다음 거래일. 이날 종가에 매매한다
    boundaries:  trade_days에 마지막 보유 월이 끝나는 매매일을 더한 것
    months:      보유 월의 이름
    """

    def __init__(self, first, last):
        returns = pd.read_parquet(WORK / 'tret.parquet')
        volumes = pd.read_parquet(WORK / 'vol.parquet')
        days = list(returns.index)
        next_day = dict(zip(days, days[1:]))
        month_end_days = month_ends(days)

        self.signal_days = [day for day in month_end_days
                            if day >= FIRST_SIGNAL and first <= to_month(next_day[day]) <= last]
        self.trade_days = [next_day[day] for day in self.signal_days]
        following_month_end = month_end_days[month_end_days.index(self.signal_days[-1]) + 1]
        self.end = next_day[following_month_end]
        self.boundaries = self.trade_days + [self.end]
        self.months = [to_month(day) for day in self.trade_days]

        self.returns = returns.loc[:self.end]
        self.volumes = volumes.loc[:self.end]
        factors = pd.read_parquet(WORK / 'factors.parquet')
        self.factors = factors[factors.basDt.isin(self.signal_days)]
        self.scored = self.factors[self.factors.ok]        # 다섯 팩터가 모두 있는 종목

        self.market_price = self._etf_price(MARKET)
        self.risk_free = self._monthly_returns(self._etf_price(CASH))

    def _etf_price(self, code):
        table = pd.read_parquet(RAW / f'etf_{code}.parquet')
        price = table[table.srtnCd.str[-6:] == code].set_index('basDt').clpr
        return price.sort_index().reindex(self.returns.index)

    def _monthly_returns(self, price):
        values = price.reindex(self.boundaries).values
        return pd.Series(values[1:] / values[:-1] - 1, index=self.months)

    def market(self):
        """시장 ETF의 월 수익률과 일별 순자산."""
        price = self.market_price.loc[self.trade_days[0]:self.end]
        return self._monthly_returns(self.market_price), price / price.iloc[0]

    def top(self, column='score', factors=None):
        """매매일마다 column 값이 큰 N_HOLD 종목."""
        factors = self.factors if factors is None else factors
        targets = {}
        for signal_day, trade_day in zip(self.signal_days, self.trade_days):
            stocks = factors[factors.basDt == signal_day].dropna(subset=column)
            if len(stocks):
                targets[trade_day] = list(stocks.nlargest(N_HOLD, column).code)
        return targets

    def universe(self, scored_only=False):
        """매매일마다 투자 범위 전체."""
        factors = self.scored if scored_only else self.factors
        return {trade_day: list(factors[factors.basDt == signal_day].code)
                for signal_day, trade_day in zip(self.signal_days, self.trade_days)}

    def run(self, targets, **options):
        """백테스트 결과: 월 수익률, 일별 순자산, 매매 기록."""
        nav, log = simulate(targets, self.returns, self.volumes, self.end, **options)
        boundaries = [day for day in self.boundaries if day >= min(targets)]
        return period_returns(nav, log, boundaries), nav, log

    def with_next_return(self):
        """팩터가 있는 종목에 다음 보유 월의 배당 포함 수익률(fwd)을 붙인다."""
        parts = []
        for signal_day, start, end in zip(self.signal_days, self.boundaries, self.boundaries[1:]):
            codes = self.scored[self.scored.basDt == signal_day].code
            window = self.returns.loc[start:end].iloc[1:].reindex(columns=codes)
            next_return = (1 + window.fillna(0)).prod() - 1
            parts.append(pd.DataFrame({'basDt': signal_day, 'code': codes.values, 'fwd': next_return.values}))
        return self.scored.merge(pd.concat(parts), on=['basDt', 'code'])
