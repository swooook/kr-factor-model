"""전체 재실행.

  python run_all.py           받아 둔 원자료로 계산만 다시 한다(약 2분)
  python run_all.py collect   수집부터 한다(가격만 약 1시간, 이어받기 가능)

최종 시험은 한 번만 실행하는 규칙이라 다시 하지 않고, 저장된 결과가 똑같이 나오는지만 확인한다.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

COLLECT = [
    'src/c1_prices.py',          # 일별 시세
    'src/s1_panel.py',
    'src/c4_industry.py',        # 업종
    'src/s2_candidates.py',      # 재무를 받을 회사를 정한다
    'src/c3_dart.py',            # 재무
    'src/c5_dividend.py',        # 배당
]
ANALYZE = [
    'tests/test_backtest.py',    # 백테스트 엔진 시험
    'src/s1_panel.py',           # 수익률 행렬
    'src/s2_candidates.py',      # 월말 후보 종목
    'src/s3_factors.py',         # 팩터
    'src/s4_quality.py',         # 가격 품질 점검
    'src/m1_valid.py',           # 검증 구간 분석
    'src/a1_checks.py',          # 미래 정보 시험 등
]
REPORT = [
    'src/a3_posthoc.py',         # 사후 해석
    'src/r1_figures.py',         # 그림
]


def run(script, *arguments):
    print('==', script, *arguments, flush=True)
    command = [sys.executable, '-X', 'utf8', '-W', 'ignore', str(ROOT / script), *arguments]
    if subprocess.run(command, cwd=ROOT).returncode:
        sys.exit(f'{script} 실패')


def main():
    if sys.argv[1:] not in ([], ['collect']):
        sys.exit(__doc__)
    if sys.argv[1:] == ['collect']:
        for script in COLLECT:
            run(script)
    for script in ANALYZE:
        run(script)
    if not (ROOT / 'results/final_decision.json').exists():
        sys.exit('규칙을 확정했다면 src/m2_final.py freeze 후 src/m2_final.py를 한 번 실행하세요.')
    run('src/m2_final.py', 'verify')
    for script in REPORT:
        run(script)


if __name__ == '__main__':
    main()
