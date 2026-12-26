"""OpenDART 호출 공통 함수. 키는 .env에서 읽고 어떤 출력에도 넣지 않는다."""
import re
import threading
import time

import requests

from config import ROOT

BASE_URL = 'https://opendart.fss.or.kr/api/'
ANNUAL_REPORT = '11011'          # 사업보고서 코드
MIN_INTERVAL = 0.2               # 모든 스레드를 합쳐 초당 5건을 넘지 않는다
MAX_TRIES = 4

KEY = re.search(r'DART_API_KEY=(\S+)', (ROOT / '.env').read_text(encoding='utf-8-sig')).group(1)

_lock = threading.Lock()
_last_call = 0.0


class DartError(RuntimeError):
    pass


def _wait_turn():
    global _last_call
    with _lock:
        time.sleep(max(0, _last_call + MIN_INTERVAL - time.time()))
        _last_call = time.time()


def get(path, **params):
    """응답 객체를 돌려준다. 실패하면 간격을 늘려 가며 다시 시도한다."""
    reason = ''
    for attempt in range(MAX_TRIES):
        _wait_turn()
        try:
            response = requests.get(BASE_URL + path, params={'crtfc_key': KEY, **params}, timeout=30)
            if response.status_code == 200:
                return response
            reason = response.status_code
        except requests.RequestException as error:
            reason = type(error).__name__     # 오류 문장에는 키가 든 주소가 있어 종류만 남긴다
        time.sleep(1 + 2 * attempt)
    raise DartError(f'{path} {reason}')


def rows(path, **params):
    """JSON 응답의 list를 돌려준다. 자료가 없으면 빈 목록이다."""
    body = get(path, **params).json()
    if body['status'] == '013':               # 자료 없음
        return []
    if body['status'] != '000':
        raise DartError(f"{path} {body['status']} {body['message']}")
    return body.get('list', [])
