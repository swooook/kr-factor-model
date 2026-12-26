"""수집 5: OpenDART 배당. 주당 배당금 대신 현금배당수익률을 써서 액면분할의 영향을 피한다."""
import pandas as pd

from c3_dart import candidate_companies, read_json, run_parallel, to_number, write_json
from config import RAW, WORK
from dart import ANNUAL_REPORT, rows

FOLDER = RAW / 'dart/div'
FIRST_YEAR = 2020


def fetch_yields(task):
    """보고서 하나에 당기·전기·전전기 3년치가 있다. 결과: [(회사, 연도, 배당수익률 %), ...]"""
    corp_code, year = task
    path = FOLDER / f'{corp_code}_{year}.json'
    if not path.exists():
        found = rows('alotMatter.json', corp_code=corp_code, bsns_year=str(year), reprt_code=ANNUAL_REPORT)
        common_stock = [row for row in found
                        if row['se'].replace(' ', '').startswith('현금배당수익률')
                        and '우선' not in (row.get('stock_knd') or '')]
        write_json(path, [[row['thstrm'], row['frmtrm'], row['lwfr']] for row in common_stock[:1]])
    saved = read_json(path)
    if not saved:
        return []
    return [(corp_code, year - i, to_number(value)) for i, value in enumerate(saved[0])]


def main():
    FOLDER.mkdir(exist_ok=True)
    stock_codes = candidate_companies()
    yields = {}
    for report_year in (2025, 2022, 2024, 2023, 2021, 2020):      # 3년치씩 겹치므로 빈 해가 있는 회사만 더 조회
        covered_years = [year for year in range(report_year - 2, report_year + 1) if year >= FIRST_YEAR]
        todo = [(corp_code, report_year) for corp_code in stock_codes.index
                if not all((corp_code, year) in yields for year in covered_years)]
        for found in run_parallel(fetch_yields, todo, workers=3):
            for corp_code, year, value in found:
                yields.setdefault((corp_code, year), value)
        print(report_year, '조회', len(todo), flush=True)

    table = pd.DataFrame([(stock_codes[corp_code], year, value)
                          for (corp_code, year), value in yields.items() if year >= FIRST_YEAR],
                         columns=['code', 'year', 'yield_pct']).fillna({'yield_pct': 0})
    table.to_parquet(WORK / 'dividend.parquet')
    print('배당 자료', len(table), '배당 있음', int((table.yield_pct > 0).sum()),
          '20% 초과', table[table.yield_pct > 20].values.tolist())


if __name__ == '__main__':
    main()
