"""수집 1: 공공데이터포털 금융위원회 시세(2020-01-02~). .env의 DATA_GO_KR_KEY가 필요하다.

  python src/c1_prices.py check   표본 점검: 상장폐지 종목 포함 여부, 액면분할 등락률
  python src/c1_prices.py         전체 수집(하루치 전 종목이 1~2회 호출, 이어받기 가능)

초당 3건 이하, 하루 한도 10,000건 안에서 쓴다. 키가 든 주소는 오류 메시지에 넣지 않는다.
"""
import re
import sys
import time
from urllib.parse import unquote

import pandas as pd
import requests

from config import CASH, DATA_END, MARKET, PRICE_START, RAW, ROOT

BASE_URL = 'https://apis.data.go.kr/1160100/'
STOCK = 'GetStockSecuritiesInfoService_V3/getStockPriceInfo_V3'
ETF = 'GetSecuritiesProductInfoService_V3/getETFPriceInfo_V3'
INDEX = 'GetMarketIndexInfoService_V3/getStockMarketIndex_V3'

KODEX200 = '069500'
NUMERIC_COLUMNS = ['clpr', 'fltRt', 'vs', 'trqu', 'trPrc', 'lstgStCnt', 'mrktTotAmt']
ROWS_PER_PAGE = 3000
MIN_INTERVAL = 0.35
MAX_TRIES = 4

_last_call = 0.0


def load_key():
    match = re.search(r'^DATA_GO_KR_KEY=(\S+)', (ROOT / '.env').read_text(encoding='utf-8-sig'), re.M)
    if not match:
        sys.exit('.env에 DATA_GO_KR_KEY가 없습니다.')
    return unquote(match[1])                  # 포털의 인코딩 키와 디코딩 키를 모두 받는다


KEY = load_key()


def wait_turn():
    global _last_call
    time.sleep(max(0, _last_call + MIN_INTERVAL - time.time()))
    _last_call = time.time()


def hide_key(text):
    return text.replace(KEY, '***')


def fetch_page(operation, page_no, **filters):
    """한 쪽을 받는다. 일시적인 오류는 다시 시도하고, 인증·한도 오류는 바로 멈춘다."""
    params = dict(serviceKey=KEY, resultType='json', numOfRows=ROWS_PER_PAGE, pageNo=page_no, **filters)
    for attempt in range(MAX_TRIES):
        wait_turn()
        try:
            response = requests.get(BASE_URL + operation, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if response.status_code == 200:
            return parse_body(operation, response)
        if response.status_code in (401, 403, 404, 429):
            sys.exit(f'{operation} HTTP {response.status_code}: {hide_key(response.text)[:200]}')
        time.sleep(3 * (attempt + 1))
    sys.exit(f'{operation} 반복 실패. 잠시 뒤 다시 실행하세요.')


def parse_body(operation, response):
    try:
        data = response.json()
    except ValueError:
        sys.exit(f'{operation} 오류 응답: {hide_key(response.text)[:300]}')
    data = data.get('response', data)
    if data['header']['resultCode'] not in ('00', '0'):
        sys.exit(f"{operation} 오류: {data['header']}")
    return data['body']


def page_items(body):
    """API는 결과가 한 건이면 목록이 아니라 사전 하나를 준다."""
    items = body.get('items') or {}
    if isinstance(items, dict):
        items = items.get('item', [])
    return [items] if isinstance(items, dict) else items


def fetch(operation, **filters):
    """모든 쪽을 받아 표로 만든다. 받은 행 수가 전체 건수와 다르면 멈춘다."""
    records, page_no = [], 1
    while True:
        body = fetch_page(operation, page_no, **filters)
        total = int(body['totalCount'])
        items = page_items(body)
        records += items
        if not items or len(records) >= total:
            break
        page_no += 1
    if len(records) != total:
        sys.exit(f'{operation} {filters}: {total}행 중 {len(records)}행만 받음')

    table = pd.DataFrame(records)
    for column in NUMERIC_COLUMNS:
        if column in table:
            table[column] = pd.to_numeric(table[column], errors='coerce')
    return table


def check():
    """전체 수집 전에 표본으로 확인한다. data/raw/delist.parquet(상장폐지 목록)이 필요하다."""
    first_day = fetch(STOCK, basDt=PRICE_START)
    print(PRICE_START, '행', len(first_day), first_day.mrktCtg.value_counts().to_dict())
    print(list(first_day.columns))

    delisted = pd.read_parquet(RAW / 'delist.parquet')
    is_stock = (delisted.SecuGroup == '주권') & delisted.Market.isin(['KOSPI', 'KOSDAQ'])
    delisted = delisted[is_stock & (delisted.DelistingDate > '2020-01-02')]
    found = delisted[delisted.Symbol.isin(set(first_day.srtnCd.str[-6:]))]
    print('이후 상장폐지된 종목이 첫날 자료에 있는 수', len(found))
    for stock in found.sample(5, random_state=1).itertuples():
        history = fetch(STOCK, likeSrtnCd=stock.Symbol)
        print(stock.Symbol, stock.Name, '상폐일', stock.DelistingDate.date(),
              '자료', history.basDt.min(), '~', history.basDt.max(), len(history))

    split = fetch(STOCK, likeSrtnCd='035720', beginBasDt='20210407', endBasDt='20210420').sort_values('basDt')
    print('카카오 5:1 분할')
    print(split[['basDt', 'clpr', 'vs', 'fltRt', 'lstgStCnt', 'trqu']].to_string(index=False))

    etf = fetch(ETF, likeSrtnCd=KODEX200, beginBasDt='20241201', endBasDt='20241210')
    print('KODEX 200', etf[['basDt', 'clpr', 'fltRt']].values.tolist()[:3])

    index = fetch(INDEX, basDt='20241210')
    print('지수', len(index), [name for name in index.idxNm if 'TR' in name or name in ('코스피', '코스피 200')])


def collect():
    folder = RAW / 'px'
    folder.mkdir(parents=True, exist_ok=True)
    days = pd.Series(pd.bdate_range(PRICE_START, DATA_END).strftime('%Y%m%d'))
    month_end_days = set(days.groupby(days.str[:6]).tail(4))        # 신호에 쓰는 월말 부근부터 받는다
    todo = [day for day in days if not (folder / f'{day}.parquet').exists()]
    todo.sort(key=lambda day: (day not in month_end_days, day))

    print('남은 날짜', len(todo), flush=True)
    for i, day in enumerate(todo):
        fetch(STOCK, basDt=day).to_parquet(folder / f'{day}.parquet')      # 휴장일은 빈 파일
        if i % 200 == 0:
            print(i, day, flush=True)

    for code in (MARKET, CASH, KODEX200):
        fetch(ETF, likeSrtnCd=code, beginBasDt=PRICE_START).to_parquet(RAW / f'etf_{code}.parquet')
    print('완료')


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        check()
    else:
        collect()
