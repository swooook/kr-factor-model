"""가공 2: 월말 후보 종목.

그날 실제로 상장돼 있던 종목에서 재무가 필요 없는 조건만 적용하고 시가총액 순위를 매긴다.
이후 상장폐지된 종목도 그날 상장돼 있었다면 들어간다.
"""
import pandas as pd

from config import FIRST_SIGNAL, INCLUDE_HOLDING, RAW, WORK
from s1_panel import keep_listed, month_ends

# 주식처럼 상장된 인프라·부동산 펀드. 리츠와 같은 이유로 뺀다
FUNDS = {'088980': '맥쿼리인프라', '094800': '맵스리얼티', '415640': 'KB발해인프라'}
OUTPUT_COLUMNS = ['basDt', 'code', 'itmsNm', 'mrktCtg', 'clpr', 'mrktTotAmt', 'trPrc', 'rank']


def is_financial(industry, corp_name):
    """금융·보험업(표준산업분류 64~66). 일반 지주회사(64992)도 여기에 들어간다."""
    financial = industry.str[:2].isin(['64', '65', '66'])
    if INCLUDE_HOLDING:
        financial_group = corp_name.str.contains('금융|메리츠')
        financial &= ~(industry.str.startswith('64992') & ~financial_group)
    return financial


def select(stocks, companies):
    """하루치 종목에 제외 조건을 적용한다. n_으로 시작하는 열에 단계별 종목 수를 남긴다."""
    counts = {'전체': len(stocks)}
    stocks = stocks[stocks.code.str.endswith('0')]         # 보통주는 종목코드가 0으로 끝난다
    counts['보통주'] = len(stocks)

    name = stocks.itmsNm
    industry = stocks.code.map(companies.induty_code).fillna('')
    corp_name = stocks.code.map(companies.corp_name).fillna('')

    spac = name.str.contains('스팩|기업인수목적')
    named_reit = name.str.contains('리츠|위탁관리부동산') & ~name.str.contains('메리츠')
    reit = named_reit | industry.str.startswith('6811') | stocks.code.isin(FUNDS)
    financial = is_financial(industry, corp_name)
    halted = ~(stocks.trqu > 0)

    # 사유가 겹치면 앞의 사유로만 센다
    counts['스팩'] = int(spac.sum())
    counts['리츠·펀드'] = int((reit & ~spac).sum())
    counts['금융'] = int((financial & ~spac & ~reit).sum())
    counts['거래정지'] = int((halted & ~financial & ~spac & ~reit).sum())
    counts['업종모름'] = int((industry == '').sum())

    stocks = stocks[~(spac | reit | financial | halted)].sort_values('mrktTotAmt', ascending=False)
    stocks['rank'] = range(1, len(stocks) + 1)
    counts['후보'] = len(stocks)
    return stocks[OUTPUT_COLUMNS].assign(**{f'n_{key}': value for key, value in counts.items()})


def build():
    companies = pd.read_parquet(WORK / 'company.parquet').set_index('code')
    daily = {path.stem: pd.read_parquet(path) for path in sorted((RAW / 'px').glob('*.parquet'))}
    trading_days = [day for day, table in daily.items() if len(table)]
    signal_days = [day for day in month_ends(trading_days) if day >= FIRST_SIGNAL]
    candidates = pd.concat([select(keep_listed(daily[day]), companies) for day in signal_days])
    candidates.to_parquet(WORK / 'candidates.parquet')
    return candidates


if __name__ == '__main__':
    result = build()
    print(result.basDt.nunique(), '개월')
    print(result.groupby('basDt').first().filter(like='n_').iloc[[0, -1]].T)
    print('상위 600에 든 종목 수', result[result['rank'] <= 600].code.nunique())
