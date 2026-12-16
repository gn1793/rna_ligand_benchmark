# RNA–리간드 구조 예측 벤치마크 · 10 Å 포켓

[후보별 채점표](data/candidate-scores-10a.csv)

공개 실험 구조에서 선별한 RNA–리간드 67개 조합으로 AlphaFold 3(AF3)와 Boltz-2를 비교했다. 각 조합에 세 조건을 적용해 조건당 50개씩 총 10,050개 구조를 예측했다. 실험 참조가 두 개인 조합 7개를 각각 두 번 평가해 후보와 참조 간 비교는 총 11,100건이다.

**10 Å 포켓**은 실험 리간드와의 최단 중원자 거리가 10 Å 이내인 RNA 잔기 전체다. 실험 포켓은 채점 단계에만 사용했다. 접촉은 중원자 간 거리 4 Å 이하, 구조 예측 성공은 각 RMSD 2 Å 미만으로 판정했다.

## 주요 결과

각 열은 67개 조합 중 모델이 1위로 선정한 후보가 해당 기준을 만족한 조합 수다. 세 지표 동시 성공은 한 후보가 RNA, 포켓, 리간드의 전역 기준을 모두 충족한 경우다.

| 조건 | RNA 전역 | 포켓 전역 | 포켓 국소 | 리간드 전역 | 세 지표 동시 성공 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AF3 단일 서열 | 8 | 6 | 10 | 5 | 3 |
| AF3 RNA MSA | 8 | 8 | 14 | 7 | 3 |
| Boltz-2 단일 서열 | 7 | 7 | 16 | 6 | 1 |

전역 정렬은 전체 RNA의 C1′ 원자를, 국소 정렬은 10 Å 포켓의 C1′ 원자를 사용한다. 포켓 RMSD 자체는 대응하는 포켓 중원자로 계산한다.

![왼쪽은 1위 리간드 전역 RMSD의 누적 분포다. 오른쪽은 상동 서열이 추가된 32개 조합에서 AF3의 RMSD 변화다.](docs/structure-10a.png)

오른쪽 그래프에서 점 하나는 한 조합을 나타낸다. 음수는 MSA를 사용했을 때 오차가 줄어든 경우다. 상동 서열이 추가된 32개 조합 중 25개에서 포켓 국소 RMSD가 감소했다.

## 공개 CSV로 결과표와 그래프 재현

저장소 최상위에서 Python 3.12로 실행한다. 표 계산에는 NumPy만 필요하다. 그래프에는 Matplotlib이 추가로 필요하다. 이 단계는 GPU, 예측 좌표, 모델 설치 없이 실행할 수 있다.

```bash
python3 -m pip install numpy==1.26.4 matplotlib==3.11.0
python3 analysis/summarize.py --output recomputed/results
python3 analysis/plot.py --results recomputed/results --output recomputed/figures
```

[결과표 7개](results)와 비교할 수 있도록 출력을 `recomputed/`에 저장한다. [샘플링 곡선](docs/sampling-curve.png)은 후보 수를 5개부터 50개까지 늘리면서 성공 후보가 존재하는 경우와 1위가 성공한 경우를 구분해 보여 준다.

## 모델 실행부터 10 Å 포켓 평가까지

| 단계 | 코드 | 역할 |
| --- | --- | --- |
| 1. 입력 준비 | [실험 구조](src/rl_prepare.py) · [모델 입력](src/rl_inputs.py) · [RNA MSA](src/rl_msa_prepare.py) | 74개 실험 참조에서 공통 평가 대상 67개 구성 |
| 2. 샘플링 | [모델 호출](src/rl_infer.py) · [시드별 실행과 순위 산정](src/rl_msa_infer.py) · [50개 후보 실행](src/run_benchmark.py) | AF3 단일 서열, AF3 RNA MSA, Boltz-2 단일 서열에서 각각 시드 42–51 × 후보 5개 |
| 3. 구조 채점 | [전역 채점](src/score_candidates.py) · [정렬과 원자 대응](src/rl_score.py) · [10 Å 재채점](src/rescore_10a.py) | 전역·국소 RMSD, 접촉 재현율, 최소 거리, 리간드 신뢰도 계산 |
| 4. 통계와 시각화 | [집계](analysis/summarize.py) · [신뢰구간](analysis/intervals.py) · [그래프](analysis/plot.py) | 후보 생성과 순위 선정, 포켓 오차, MSA 효과 분석 |

새로 예측하려면 두 모델과 데이터베이스를 별도로 준비한다. 가중치, 원시 구조 파일, 실행 로그는 포함하지 않았다. 샘플링과 전역 채점을 마친 Linux 환경에서는 다음 명령으로 10 Å 포켓을 채점한다.

```bash
python3 -m pip install -r requirements.txt
python3 src/rescore_10a.py --root . --output recomputed/data --workers 4
python3 analysis/summarize.py --data recomputed/data --output recomputed/results
python3 analysis/plot.py --results recomputed/results --output recomputed/figures
```

기존 실행 결과를 사용하려면 `--root`에 해당 실행의 `data/`와 `results/`가 함께 있는 디렉터리를 지정한다.

## 검증 범위

공개 채점표는 기존 AF3와 Boltz-2 예측 좌표를 10 Å 기준으로 다시 채점한 결과다. 보존된 구조 분석 코드의 포켓 반경은 4 Å였다. 10 Å 포켓 정의를 적용해 분석 코드를 다시 구성하고, 전역 RNA와 리간드 RMSD를 기존 채점 기록과 대조했다. 기존 분석의 난수 시드를 확인할 수 없어 공개본에서는 시드 `20261212`로 신뢰구간을 다시 계산했다. AF3의 신뢰구간 끝값 차이는 최대 0.09%p다.
