"""가격 자료의 품질 점검. 결과는 results/quality.csv에 남긴다."""
import pandas as pd

from config import DATA_END, MARKET, N_UNIVERSE, RAW, WORK
from storage import save_csv

BIG_MOVE_COLUMNS = ['basDt', 'code', 'itmsNm', 'prev', 'base', 'clpr', 'ret', 'prev_sh', 'lstgStCnt', 'trqu']


def main():
    daily = pd.read_parquet(WORK / 'long.parquet')
    candidates = pd.read_parquet(WORK / 'candidates.parquet')
    in_universe = set(candidates[candidates['rank'] <= N_UNIVERSE].code)
    stocks = daily[daily.code.isin(in_universe)]           # 한 번이라도 투자 범위에 든 종목
    days = sorted(daily.basDt.unique())

    checks = []

    def add(item, result, note=''):
        checks.append(dict(항목=item, 결과=result, 설명=note))

    # 날짜와 종목 수
    etf_days = {day for day in pd.read_parquet(RAW / f'etf_{MARKET}.parquet').basDt if day <= DATA_END}
    n_stocks = daily.groupby('basDt').size()
    add('거래일 수', len(days), f'{days[0]}~{days[-1]}')
    add('ETF 거래일과 불일치', len(set(days) ^ etf_days))
    add('하루 종목 수 최소·최대', f'{n_stocks.min()}~{n_stocks.max()}')
    add('전날보다 종목 수가 1% 넘게 바뀐 날', int((n_stocks.pct_change().abs() > .01).sum()))

    # 값끼리 맞는지
    cap_ratio = daily.clpr * daily.lstgStCnt / daily.mrktTotAmt
    add('종가 0·결측', int((~(daily.clpr > 0)).sum()))
    add('시가총액 = 종가×주식수 불일치(0.1% 초과)', int(((cap_ratio - 1).abs() > .001).sum()))
    add('계산한 수익률과 공식 등락률 불일치(0.02%p 초과)',
        int(((daily.ret - daily.fltRt / 100).abs() > .0002).sum()))

    # 분할·권리락과 큰 가격 변동
    is_adjusted = (stocks.base / stocks.prev - 1).abs() > .005
    add('기준가 조정일(분할·병합·권리락 등, 범위 종목)', int(is_adjusted.sum()),
        f'{stocks[is_adjusted].code.nunique()}종목')

    big_moves = stocks[stocks.ret.abs() > .305]
    add('가격제한폭 30%를 넘은 날(범위 종목)', len(big_moves), '정리매매·재상장 등. 목록은 quality_big_moves.csv')

    share_change = stocks[(stocks.lstgStCnt / stocks.prev_sh - 1).abs() > .3]
    not_adjusted = (share_change.base / share_change.prev - 1).abs() < .005
    add('주식 수가 30% 넘게 바뀐 날(범위 종목)', len(share_change),
        f'그중 기준가 조정이 같은 날 없는 경우 {int(not_adjusted.sum())}')

    # 빠지거나 끝난 자료
    day_number = {day: i for i, day in enumerate(days)}
    span = stocks.groupby('code').basDt.agg(['min', 'max', 'size'])
    n_missing = span['max'].map(day_number) - span['min'].map(day_number) + 1 - span['size']
    n_missing = n_missing[n_missing > 0]
    add('중간에 자료가 빠진 종목(범위 종목)', len(n_missing), f'{n_missing.to_dict()}')
    add('자료가 중간에 끝난 종목(상장폐지·합병)', int((span['max'] < days[-1]).sum()), '마지막 거래 가격까지 손익에 포함')

    result = pd.DataFrame(checks)
    save_csv(result, 'quality.csv', index=False)
    save_csv(big_moves[BIG_MOVE_COLUMNS], 'quality_big_moves.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
