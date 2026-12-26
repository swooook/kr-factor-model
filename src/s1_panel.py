"""가공 1: 일별 자료를 날짜×종목 행렬로 만든다.

수익률은 거래소 기준가(종가 - 대비)로 계산한다. 기준가에는 액면분할과 권리락이 반영돼 있어
수정주가 없이도 이어 붙일 수 있다.
"""
import numpy as np
import pandas as pd

from config import DATA_END, RAW, WORK

MATRICES = {'ret': 'ret', 'close': 'clpr', 'cap': 'mrktTotAmt', 'vol': 'trqu'}      # 파일 이름: 열 이름


def load_daily():
    """휴장일의 빈 파일을 빼고 하나로 합친다. code는 6자리 종목코드다."""
    files = [path for path in sorted((RAW / 'px').glob('*.parquet')) if path.stem <= DATA_END]
    tables = [table for table in map(pd.read_parquet, files) if len(table)]
    return keep_listed(pd.concat(tables, ignore_index=True))


def keep_listed(table):
    """코스피·코스닥 종목만 남긴다(코넥스 제외)."""
    table = table[table.mrktCtg.isin(['KOSPI', 'KOSDAQ'])]
    return table.assign(code=table.srtnCd.str[-6:])


def month_ends(days):
    """달마다 마지막 거래일. 자료의 마지막 달은 아직 끝나지 않았으므로 뺀다."""
    days = pd.Series(days, index=days)
    return days.groupby(days.str[:6]).last().tolist()[:-1]


def build():
    daily = load_daily()
    assert not daily.duplicated(['basDt', 'code']).any()
    daily = daily.sort_values(['code', 'basDt'])

    base_price = daily.clpr - daily.vs
    daily['ret'] = np.where(base_price > 0, daily.clpr / base_price - 1, np.nan)
    is_first_day = ~daily.duplicated('code')
    daily.loc[is_first_day, 'ret'] = np.nan                # 상장 첫날의 공모가 대비 수익률은 뺀다

    by_stock = daily.groupby('code')                       # 아래 세 열은 품질 점검에 쓴다
    daily['prev'] = by_stock.clpr.shift()
    daily['prev_sh'] = by_stock.lstgStCnt.shift()
    daily['base'] = base_price
    daily.to_parquet(WORK / 'long.parquet')

    for name, column in MATRICES.items():
        daily.pivot(index='basDt', columns='code', values=column).to_parquet(WORK / f'{name}.parquet')
    names = daily.pivot(index='basDt', columns='code', values='itmsNm').ffill().iloc[-1]
    names.rename('name').to_frame().to_parquet(WORK / 'names.parquet')
    return daily


if __name__ == '__main__':
    panel = build()
    print('거래일', panel.basDt.nunique(), '종목', panel.code.nunique(), panel.basDt.min(), panel.basDt.max())
