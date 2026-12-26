"""결과 저장 함수."""
import json

from config import RES


def save_csv(table, name, index=True):
    """엑셀에서 한글이 깨지지 않도록 BOM을 붙여 저장한다."""
    table.to_csv(RES / name, index=index, encoding='utf-8-sig')


def save_json(data, name):
    (RES / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf8')


def load_json(name):
    return json.loads((RES / name).read_text(encoding='utf8'))
