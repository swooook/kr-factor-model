"""가공 3: 월말마다 투자 범위(시가총액 상위 500)를 확정하고 다섯 팩터를 만든다.

그날까지 알 수 있던 정보만 쓴다. 재무는 접수일 다음 거래일부터 반영한다.
"""
import pandas as pd

from config import (FACTORS, FIRST_SIGNAL, MAX_REPORT_AGE_DAYS, MIN_PRICE_DAYS, N_UNIVERSE, WORK)
from s1_panel import month_ends
from storage import save_csv

CANDIDATE_RANK = 700             # 자본잠식 종목을 빼고도 500종목이 남도록 여유를 둔 순위
VOLATILITY_DAYS = 252
MAX_DIVIDEND_YIELD = 20          # %, 이보다 큰 값은 20%로 자른다


def load_reports():
    reports = pd.read_parquet(WORK / 'reports.parquet')
    reports['period_end'] = pd.to_datetime(reports.period, format='%Y.%m') + pd.offsets.MonthEnd(0)
    reports['is_krw'] = reports.currency.fillna('KRW').isin(['KRW', ''])
    return reports.dropna(subset='asset')


def reports_as_of(reports, day):
    """day 전날까지 접수된 보고서 중 회사마다 가장 최근 결산기의 가장 늦은 접수본."""
    age = (pd.Timestamp(day) - reports.period_end).dt.days
    known = reports[(reports.rcept < day) & (age <= MAX_REPORT_AGE_DAYS)]
    latest = known.sort_values(['period_end', 'rcept_no']).drop_duplicates('code', keep='last')
    return latest.set_index('code')


def rank(values):
    """종목 간 순위를 0~1로 바꾼다. 클수록 점수가 높다."""
    return values.rank(pct=True)


def add_factors(stocks, reports, momentum, volatility):
    """원지표(bp, ep, q, mom, vol)와 팩터 순위, 다섯 팩터를 같은 비중으로 평균한 score를 붙인다."""
    cap = stocks.mrktTotAmt
    is_krw = reports.is_krw.eq(True)                       # 외화 재무는 시가총액과 비교할 수 없어 뺀다
    stocks['bp'] = (reports.equity / cap).where(is_krw)
    stocks['ep'] = (reports.ni / cap).where(is_krw)
    stocks['q'] = (reports.op / reports.asset).where(is_krw)
    stocks['mom'] = momentum
    stocks['vol'] = volatility
    stocks['kind'], stocks['rcept'], stocks['period'] = reports.kind, reports.rcept, reports.period

    stocks['value'] = rank((rank(stocks.bp) + rank(stocks.ep)) / 2)
    stocks['quality'] = rank(stocks.q)
    stocks['momentum'] = rank(stocks.mom)
    stocks['lowvol'] = rank(-stocks.vol)
    stocks['size'] = rank(-cap)
    stocks['ok'] = stocks[FACTORS].notna().all(axis=1)
    stocks['score'] = stocks[FACTORS].mean(axis=1).where(stocks.ok)
    return stocks


def quality_row(day, stocks, reports, n_impaired):
    has_report = reports.asset.notna()
    return dict(
        월말=day,
        범위=len(stocks),
        사용가능=int(stocks.ok.sum()),
        재무없음=int((~has_report).sum()),
        외화=int((has_report & ~reports.is_krw.eq(True)).sum()),
        영업이익없음=int((has_report & reports.op.isna()).sum()),
        가격이력부족=int((stocks.mom.isna() | stocks.vol.isna()).sum()),
        자본잠식제외=n_impaired,
        정정전원본사용=int((reports.kind == '원본').sum()),
        최소시총억=int(stocks.mrktTotAmt.min() / 1e8),
    )


def build_factors(returns, volumes):
    candidates = pd.read_parquet(WORK / 'candidates.parquet')
    candidates = candidates[candidates['rank'] <= CANDIDATE_RANK]
    all_reports = load_reports()

    price_index = (1 + returns.fillna(0)).cumprod().where(volumes.notna())       # 배당을 뺀 누적 수익률
    traded_returns = returns.where(volumes > 0)                                  # 거래정지일은 변동성에서 뺀다
    months = month_ends(list(returns.index))

    factor_tables, quality_rows = [], []
    for i, day in enumerate(months):
        if day < FIRST_SIGNAL:
            continue
        stocks = candidates[candidates.basDt == day].set_index('code')
        reports = reports_as_of(all_reports, day).reindex(stocks.index)
        assert (reports.rcept.dropna() < day).all()

        impaired = (reports.equity <= 0) | (reports.equity < reports.capital)    # 자본잠식
        stocks = stocks[~impaired].head(N_UNIVERSE).copy()
        reports = reports.reindex(stocks.index)

        # 모멘텀: 최근 1개월을 뺀 12개월 수익률
        momentum = price_index.loc[months[i - 1]] / price_index.loc[months[i - 12]] - 1
        # 저변동성: 최근 1년 일별 수익률의 표준편차
        window = traded_returns.loc[:day].iloc[-VOLATILITY_DAYS:].reindex(columns=stocks.index)
        volatility = window.std().where(window.notna().sum() >= MIN_PRICE_DAYS)

        stocks = add_factors(stocks, reports, momentum.reindex(stocks.index), volatility)
        factor_tables.append(stocks.reset_index())
        quality_rows.append(quality_row(day, stocks, reports, int(impaired.sum())))

    pd.concat(factor_tables).to_parquet(WORK / 'factors.parquet')
    quality = pd.DataFrame(quality_rows)
    save_csv(quality, 'qc_universe.csv', index=False)
    return quality


def add_dividends(returns):
    """배당수익률을 결산월 끝에서 두 번째 거래일(배당락일 근사)의 수익률에 더한다."""
    dividends = pd.read_parquet(WORK / 'dividend.parquet')
    settlement_month = pd.read_parquet(WORK / 'company.parquet').set_index('code').acc_mt
    days = pd.Series(returns.index, index=returns.index)
    days_by_month = days.groupby(days.str[:6]).apply(list)

    total_returns, n_added = returns.copy(), 0
    for row in dividends[dividends.yield_pct > 0].itertuples():
        month = f"{row.year}{int(settlement_month.get(row.code, '12') or 12):02d}"
        if row.code not in total_returns or len(days_by_month.get(month, [])) < 2:
            continue
        ex_dividend_day = days_by_month[month][-2]
        if pd.notna(total_returns.at[ex_dividend_day, row.code]):
            total_returns.at[ex_dividend_day, row.code] += min(row.yield_pct, MAX_DIVIDEND_YIELD) / 100
            n_added += 1
    total_returns.to_parquet(WORK / 'tret.parquet')
    return n_added


if __name__ == '__main__':
    price_returns = pd.read_parquet(WORK / 'ret.parquet')
    trading_volumes = pd.read_parquet(WORK / 'vol.parquet')
    summary = build_factors(price_returns, trading_volumes)
    print(summary.iloc[[0, 11, 23, 35, 47, 59, -1]].T.to_string())
    print(summary.drop(columns='월말').mean().round(1).to_dict())
    print('배당을 반영한 건수', add_dividends(price_returns))
