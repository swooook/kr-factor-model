"""수집 4: OpenDART 기업개황의 업종코드(한국표준산업분류).

현재 시점의 값이며, 상장폐지 회사는 마지막으로 남은 값이다. 과거에 업종이 바뀐 회사는 구분하지 못한다.
"""
import pandas as pd

from c3_dart import corp_map, fetch_main_accounts, read_json, run_parallel, write_json
from config import RAW, WORK
from dart import DartError, get

FOLDER = RAW / 'dart/company'
FIELDS = ('corp_name', 'stock_code', 'induty_code', 'acc_mt', 'corp_cls')


def fetch_company(corp_code):
    path = FOLDER / f'{corp_code}.json'
    if not path.exists():
        body = get('company.json', corp_code=corp_code).json()
        if body['status'] not in ('000', '013'):
            raise DartError(f"company.json {body['status']}")
        write_json(path, {field: body.get(field) for field in FIELDS})
    return read_json(path)


def main():
    FOLDER.mkdir(exist_ok=True)
    stock_codes = corp_map()
    corp_codes = sorted(set(fetch_main_accounts(sorted(stock_codes.index)).corp_code))      # 재무가 있는 회사만
    found = run_parallel(fetch_company, corp_codes, workers=3)
    companies = pd.DataFrame([{'corp_code': corp_code, 'code': stock_codes[corp_code], **info}
                              for corp_code, info in zip(corp_codes, found)])
    companies.to_parquet(WORK / 'company.parquet')

    industry = companies.induty_code.fillna('')
    print('회사', len(companies), '업종코드 없음', int((industry == '').sum()),
          '금융·보험(64~66)', int(industry.str[:2].isin(['64', '65', '66']).sum()),
          '이 중 지주회사(64992)', int(industry.str.startswith('64992').sum()))


if __name__ == '__main__':
    main()
