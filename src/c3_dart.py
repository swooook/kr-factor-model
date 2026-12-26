"""수집 3: OpenDART 연간 재무.

  1. 주요계정(회사마다 가장 늦은 정정본만 나온다)
  2. 회사별 사업보고서 접수 목록
  3. 주요계정에서 비어 있는 값을 전체 재무제표로 보완
  4. 정정된 보고서의 최초 원본(XBRL)

결과는 data/work/reports.parquet이다. 한 줄이 '한 번의 접수'이고 접수일(rcept)이 붙어 있어,
어느 날짜에 어떤 숫자가 공개돼 있었는지 되살릴 수 있다.
"""
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import DATA_END, RAW, WORK
from dart import ANNUAL_REPORT, DartError, get, rows

DART_DIR = RAW / 'dart'
DART_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2018, 2026)        # 2021년 1월 신호에 2019 사업연도까지 필요하고, 한 해 여유를 둔다
CANDIDATE_RANK = 600             # 상위 500에 들 수 있는 회사만 받도록 여유를 둔 순위
COMPANIES_PER_CALL = 100

# 재무 항목: 자산총계, 자본총계, 자본금, 영업이익, 당기순이익
ITEMS = ['asset', 'equity', 'capital', 'op', 'ni']
ACCOUNT_NAME_PATTERNS = {
    'asset': '^자산총계$',
    'equity': '^자본총계$',
    'capital': '^자본금$',
    'op': '^영업이익',
    'ni': '^당기순이익',
}
STANDARD_TAGS = {
    'Assets': 'asset',
    'Equity': 'equity',
    'IssuedCapital': 'capital',
    'OperatingIncomeLoss': 'op',
    'ProfitLoss': 'ni',
}
# 당기 값이면서 연결·별도 구분 말고는 다른 조건이 없는 XBRL 문맥
CURRENT_YEAR_CONTEXT = re.compile(
    r'^CFY\d{4}[de]FY_ifrs(?:-full)?_ConsolidatedAndSeparateFinancialStatementsAxis'
    r'_ifrs(?:-full)?_(Consolidated|Separate)Member$')
NUMBER = re.compile(r'\s*-?\d+(\.\d+)?\s*')


def to_number(text):
    return pd.to_numeric(str(text).replace(',', '').strip() or None, errors='coerce')


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')


def run_parallel(function, items, workers=4):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


def corp_map():
    """고유번호 → 종목코드. 상장폐지 회사도 종목코드가 남아 있다."""
    path = DART_DIR / 'corp.parquet'
    if not path.exists():
        archive = zipfile.ZipFile(io.BytesIO(get('corpCode.xml').content))
        root = ET.fromstring(archive.read('CORPCODE.xml'))
        table = pd.DataFrame([{child.tag: (child.text or '').strip() for child in company}
                              for company in root.iter('list')])
        table[table.stock_code != ''].to_parquet(path)
    table = pd.read_parquet(path).sort_values('modify_date').drop_duplicates('stock_code', keep='last')
    return table.set_index('corp_code').stock_code


def candidate_companies():
    """시가총액 순위가 한 번이라도 CANDIDATE_RANK 안에 든 회사의 고유번호 → 종목코드."""
    candidates = pd.read_parquet(WORK / 'candidates.parquet')
    companies = corp_map()
    return companies[companies.isin(candidates[candidates['rank'] <= CANDIDATE_RANK].code)]


# 1. 주요계정 ----------------------------------------------------------------
def fetch_main_accounts(corp_codes):
    """회사·사업연도마다 한 줄. 연결재무제표가 있으면 연결, 없으면 별도를 쓴다."""
    def fetch_chunk(task):
        year, chunk = task
        path = DART_DIR / f'multi_{year}_{chunk:02d}.parquet'
        if not path.exists():
            start = chunk * COMPANIES_PER_CALL
            found = rows('fnlttMultiAcnt.json', corp_code=','.join(corp_codes[start:start + COMPANIES_PER_CALL]),
                         bsns_year=str(year), reprt_code=ANNUAL_REPORT)
            pd.DataFrame(found).astype(str).to_parquet(path)
        return pd.read_parquet(path)

    n_chunks = -(-len(corp_codes) // COMPANIES_PER_CALL)
    table = pd.concat(run_parallel(fetch_chunk, [(year, i) for year in YEARS for i in range(n_chunks)]))

    names = table.account_nm.str.replace(' ', '')
    table['item'] = None
    for item, pattern in ACCOUNT_NAME_PATTERNS.items():
        table.loc[names.str.contains(pattern), 'item'] = item
    table = table[table.item.notna()]
    table = table.assign(value=table.thstrm_amount.map(to_number)).dropna(subset='value')
    table = table.drop_duplicates(['corp_code', 'bsns_year', 'fs_div', 'item'])

    keys = ['corp_code', 'bsns_year', 'rcept_no', 'fs_div', 'currency']
    wide = table.pivot(index=keys, columns='item', values='value').reset_index().reindex(columns=keys + ITEMS)
    wide = wide.sort_values('fs_div')                      # CFS(연결)가 OFS(별도)보다 앞에 온다
    return wide.drop_duplicates(['corp_code', 'bsns_year']).reset_index(drop=True)


# 2. 접수 목록 ---------------------------------------------------------------
def fetch_filings(corp_codes):
    """사업보고서의 최초 제출과 정정 제출을 모두 받는다."""
    folder = DART_DIR / 'list'
    folder.mkdir(exist_ok=True)

    def fetch_company(corp_code):
        path = folder / f'{corp_code}.json'
        if not path.exists():
            found = rows('list.json', corp_code=corp_code, bgn_de='20160101', end_de=DATA_END,
                         pblntf_detail_ty='A001', last_reprt_at='N', page_count=100)
            write_json(path, [{key: row[key] for key in ('corp_code', 'rcept_no', 'report_nm')} for row in found])
        return read_json(path)

    filings = pd.DataFrame([row for found in run_parallel(fetch_company, corp_codes) for row in found])
    filings['period'] = filings.report_nm.str.extract(r'\((\d{4}\.\d{2})\)')[0]       # 결산 연월
    return filings.dropna(subset='period').drop_duplicates('rcept_no')


# 3. 빈 계정 보완 ------------------------------------------------------------
def fetch_full_statement(task):
    """전체 재무제표에서 표준계정으로 값을 찾는다."""
    corp_code, year = task
    path = DART_DIR / f'full/{corp_code}_{year}.json'
    if not path.exists():
        values = {}
        for statement in ('CFS', 'OFS'):
            found = rows('fnlttSinglAcntAll.json', corp_code=corp_code, bsns_year=str(year),
                         reprt_code=ANNUAL_REPORT, fs_div=statement)
            if found:
                values = pick_standard_items(found)
                values.update(rcept_no=found[0]['rcept_no'], currency=found[0].get('currency', ''), fs_div=statement)
                break
        write_json(path, values)
    return read_json(path)


def pick_standard_items(statement_rows):
    values = {}
    for row in statement_rows:
        item = STANDARD_TAGS.get(row['account_id'].split('_')[-1])
        if row['account_nm'].replace(' ', '').startswith('영업이익'):
            item = 'op'
        if not item or item in values or row['sj_div'] == 'SCE':       # SCE: 자본변동표
            continue
        amount = to_number(row['thstrm_amount'])
        if pd.notna(amount):
            values[item] = float(amount)
    return values


def find_incomplete(accounts, filings):
    """필수 값이 비었거나, 접수 목록에는 있는데 주요계정에 없는 (회사, 사업연도)."""
    missing_value = accounts[['asset', 'equity', 'op', 'ni']].isna().any(axis=1)
    incomplete = set(zip(accounts.corp_code[missing_value], accounts.bsns_year[missing_value]))

    known_filings = set(zip(accounts.corp_code, accounts.rcept_no))
    known_years = set(zip(accounts.corp_code, accounts.bsns_year))
    latest = filings.sort_values('rcept_no').drop_duplicates(['corp_code', 'period'], keep='last')
    for filing in latest.itertuples():
        year = filing.period[:4]
        is_known = ((filing.corp_code, filing.rcept_no) in known_filings
                    or (filing.corp_code, year) in known_years)
        if not is_known and int(year) in YEARS:
            incomplete.add((filing.corp_code, year))
    return sorted(incomplete)


def fill_incomplete(accounts, filings):
    tasks = find_incomplete(accounts, filings)
    print('보완 대상', len(tasks), flush=True)
    accounts = accounts.set_index(['corp_code', 'bsns_year'])
    n_filled = 0
    for key, found in zip(tasks, run_parallel(fetch_full_statement, tasks)):
        if not found:
            continue
        if key not in accounts.index:
            columns = ['rcept_no', 'fs_div', 'currency'] + ITEMS
            accounts.loc[key, :] = pd.Series({column: found.get(column) for column in columns})
            n_filled += 1
        elif found['fs_div'] == accounts.at[key, 'fs_div']:            # 연결과 별도를 섞지 않는다
            for item in ITEMS:
                if pd.isna(accounts.at[key, item]) and item in found:
                    accounts.at[key, item] = found[item]
                    n_filled += 1
    print('보완한 값', n_filled, flush=True)
    return accounts.reset_index()


# 4. 정정 전 원본 ------------------------------------------------------------
def fetch_xbrl(rcept_no):
    """XBRL에서 당기 재무 항목을 읽는다. 결과: {'Consolidated': {...}, 'Separate': {...}}"""
    path = DART_DIR / f'xbrl/{rcept_no}.json'
    if not path.exists():
        content = get('fnlttXbrl.xml', rcept_no=rcept_no, reprt_code=ANNUAL_REPORT).content
        if content[:2] == b'PK':                                       # 정상 응답은 zip 파일
            values = parse_xbrl(content)
        elif b'<status>013' in content or b'<status>014' in content:   # 자료 없음
            values = {}
        else:
            raise DartError('xbrl ' + content[:80].decode('utf8', 'replace'))
        write_json(path, values)
    return read_json(path)


def parse_xbrl(content):
    archive = zipfile.ZipFile(io.BytesIO(content))
    documents = [name for name in archive.namelist() if name.endswith('.xbrl')]
    values = {}
    if not documents:
        return values
    for element in ET.fromstring(archive.read(documents[0])).iter():
        item = STANDARD_TAGS.get(element.tag.split('}')[-1])
        context = CURRENT_YEAR_CONTEXT.match(element.get('contextRef') or '')
        if item and context and NUMBER.fullmatch(element.text or ''):
            values.setdefault(context[1], {}).setdefault(item, float(element.text))
            values['unit'] = element.get('unitRef')
    return values


def fetch_originals(corrected):
    """정정된 보고서마다 최초 원본의 값을 찾는다. first_rcept_no가 최초 접수번호다."""
    originals = []
    for report, found in zip(corrected.itertuples(), run_parallel(fetch_xbrl, corrected.first_rcept_no)):
        values = found.get('Consolidated' if report.fs_div == 'CFS' else 'Separate', {})
        if 'asset' not in values:
            continue
        originals.append(dict(
            corp_code=report.corp_code, bsns_year=report.bsns_year, rcept_no=report.first_rcept_no,
            fs_div=report.fs_div, currency=report.currency, period=report.period, kind='원본',
            **{item: values.get(item) for item in ITEMS}))
    return originals


def fix_units(originals, corrected):
    """원본 XBRL의 단위 오기(천 배, 백만 배)를 고친다. 정정본 자산총계와 1,000의 거듭제곱만큼 다를 때만 바꾼다."""
    corrected_asset = corrected.set_index(['corp_code', 'bsns_year']).asset
    n_fixed = 0
    for original in originals:
        reference = corrected_asset.get((original['corp_code'], original['bsns_year']))
        if not reference or not reference > 0 or original['asset'] <= 0:
            continue
        exponent = round(np.log10(original['asset'] / reference) / 3) * 3
        if exponent:
            n_fixed += 1
            for item in ITEMS:
                if original[item] is not None:
                    original[item] /= 10 ** exponent
    print('단위를 바로잡은 원본', n_fixed)


def main():
    for name in ('xbrl', 'full'):
        (DART_DIR / name).mkdir(exist_ok=True)

    all_companies = sorted(corp_map().index)
    print('회사', len(all_companies), flush=True)
    accounts = fetch_main_accounts(all_companies)

    stock_codes = candidate_companies()
    companies = sorted(stock_codes.index)
    accounts = accounts[accounts.corp_code.isin(companies)].reset_index(drop=True)
    print('후보 회사', len(companies), '주요계정', len(accounts), flush=True)

    filings = fetch_filings(companies)
    print('사업보고서 접수', len(filings), flush=True)
    accounts = fill_incomplete(accounts, filings)

    accounts = accounts.merge(filings[['rcept_no', 'period']], on='rcept_no', how='left')
    print('접수 목록과 연결 안 됨', int(accounts.period.isna().sum()))
    accounts['period'] = accounts.period.fillna(accounts.bsns_year + '.12')

    # 같은 결산기의 최초 접수번호를 붙인다. 최초 접수일이 더 이르면 정정된 보고서다
    first = (filings.sort_values('rcept_no').drop_duplicates(['corp_code', 'period'])
             .set_index(['corp_code', 'period']).rcept_no)
    accounts['first_rcept_no'] = [first.get((row.corp_code, row.period), row.rcept_no)
                                  for row in accounts.itertuples()]
    is_corrected = accounts.first_rcept_no.str[:8] < accounts.rcept_no.str[:8]
    corrected = accounts[is_corrected]
    print('정정된 보고서', len(corrected), flush=True)

    originals = fetch_originals(corrected)
    fix_units(originals, corrected)
    print('원본 확보', len(originals), '/', len(corrected))

    latest = accounts.drop(columns='first_rcept_no').assign(kind=np.where(is_corrected, '정정본', '최초'))
    reports = pd.concat([latest, pd.DataFrame(originals)], ignore_index=True)
    reports['code'] = reports.corp_code.map(stock_codes)
    reports['rcept'] = reports.rcept_no.str[:8]                        # 접수번호 앞 8자리가 접수일
    reports.to_parquet(WORK / 'reports.parquet')
    print(reports.groupby('kind').size().to_dict(), '통화', reports.currency.value_counts().to_dict())


if __name__ == '__main__':
    main()
