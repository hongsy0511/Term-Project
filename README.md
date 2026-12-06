# 점프 게임을 스스로 배우는 AI

소프트웨어랩(EE370) Term Project · 학번 2024105766 · 이름 홍서연

장애물을 점프로 피하는 2D 게임을 만들고, 물리 시뮬레이션으로 자동 생성한 데이터로 AI(로지스틱 회귀, MLP)가 점프 타이밍을 학습해 스스로 플레이하게 한다.

- **GitHub 저장소**: https://github.com/hongsy0511/Term-Project
- **발표 영상**: `video/발표영상.mp4`

## 1. 연계 강의

| 강의 | 프로그램에서 쓰인 곳 | 수업 실습 대비 새로 만든 것 |
|---|---|---|
| 3강 적분·미분 | 캐릭터 점프 높이를 프레임(dt = 1/30 s)마다 갱신하는 물리 엔진. Euler와 중점 방식(t + dt/2)을 구현하고 해석해 y = V₀t − gt²/2와 비교 | 적분 오차가 게임의 충돌·통과 판정을 얼마나 바꾸는지 dt별로 측정 |
| 7강 Machine Learning | 로지스틱 회귀(sigmoid, 크로스 엔트로피, 경사하강법)와 은닉층 MLP(역전파)를 numpy로 직접 구현해 "지금 점프하면 넘는가?"를 예측 | 입력 4개·데이터 1만 개, 시뮬레이터 기반 자동 라벨링, 실제 게임 플레이로 평가 |

## 2. 폴더 구조

```
TP_2024105766_홍서연/
├─ TP계획서_2024105766_홍서연.pdf
├─ README.md
├─ src/jump_ai.ipynb        # 전체 코드 (Colab 실행 결과 포함)
├─ data/                    # 노트북이 생성한 학습·테스트 데이터 (CSV)
├─ results/                 # 그래프 6개 + 플레이 데모 GIF (dt_experiment, learning_curve, decision_boundary, agent_scores, margin_experiment, data_size, demo_mlp.gif)
├─ slides/발표자료.pdf
└─ video/발표영상.mp4, video/script.txt
```

## 3. 개발 환경

- 실행 환경: Google Colab (GPU 불필요)
- Python 3.13.18, numpy 2.4.6, matplotlib 3.10.0 (Colab 실행 환경)
- 외부 라이브러리: numpy, matplotlib만 사용 (머신러닝 라이브러리 미사용)

## 4. 실행 방법

**Colab**
1. https://colab.research.google.com → 파일 → 노트북 업로드 → `src/jump_ai.ipynb`
2. `런타임 → 모두 실행` (약 3~5분)
3. 실행이 끝나면 `/content/results/`에 그래프와 GIF, `/content/data/`에 CSV가 생성된다

**로컬 (선택)**
```bash
pip install numpy matplotlib jupyter
cd src
jupyter nbconvert --to notebook --execute --inplace jump_ai.ipynb
```
로컬에서 `src/`에서 실행하면 결과가 상위 폴더의 `results/`, `data/`에 저장된다. 모든 난수는 시드가 고정되어 있어 같은 결과가 재현된다.

## 5. 결과 요약

| 항목 | 결과 |
|---|---|
| 물리 엔진 최대 높이 오차 (dt = 1/30) | Euler 0.196 m / 중점 6.1 × 10⁻¹⁵ m |
| 판정 불일치율 (dt = 1/30, 해석해 대비) | Euler 5.1% / 중점 2.1% |
| 테스트 정확도 (4,000개) | 로지스틱 86.7% / MLP 99.4% (항상 0이라고 답할 때 82.6%) |
| 게임 평균 점수 (200판, 최대 50) | 무작위 0.3 / 고정 거리 규칙(d < 3 m) 24.6 / 로지스틱 3.2 / MLP 49.3 |
| 50점 완주율 | 고정 거리 규칙 18.5% / MLP 96.5% |
| 안전 여유 0 → 2 프레임 (MLP) | 정확도 99.5% → 99.4%, 평균 점수 4.2 → 49.3 |
| 학습 데이터 1,000 → 3,000개 (MLP) | 정확도 97.6% → 99.0%, 평균 점수 6.9 → 45.6 |

**성공 기준 달성 여부** (계획서 5장)
- 중점 방식 오차 10⁻⁶ m 이하: **달성** (6.1 × 10⁻¹⁵ m)
- MLP 테스트 정확도 95% 이상: **달성** (99.4%)
- MLP 평균 점수가 최적 고정 거리 규칙의 1.5배 이상, 완주율 80% 이상: **달성** (2.0배, 96.5%)

**주요 관찰**
1. 중점 방식은 등가속도 점프에서 해석해와 일치하고, Euler는 dt에 비례하는 오차 때문에 판정이 틀어진다. 중점 방식도 판정 불일치가 0이 아닌 이유는 충돌을 프레임 시각에서만 검사하기 때문이다.
2. 안전하게 뛸 수 있는 구간은 "너무 이른 점프"와 "너무 늦은 점프" 사이의 띠 모양이라, 직선 경계의 로지스틱 회귀로는 표현할 수 없고 MLP는 표현한다 (`results/decision_boundary.png`).
3. 분류 정확도가 높아도 게임 성능은 낮을 수 있다. AI는 확률이 0.5를 처음 넘는 순간, 즉 항상 결정 경계 위에서 점프하기 때문이다. 라벨에 안전 여유(2프레임)를 두자 정확도는 그대로인데 평균 점수가 4.2점에서 49.3점으로 올랐다 (`results/margin_experiment.png`).

**한계**: 장애물이 한 번에 하나만 나오고 점프 높이가 고정이다. 학습 라벨이 시뮬레이터에서 나오므로 시뮬레이터 모델이 틀리면 AI도 틀린다.

## 6. AI 활용 내역

| 도구 | 용도 | 검증 방법 |
|---|---|---|
| Claude (Anthropic) | 주제 후보 탐색, 게임·물리·모델 코드 초안, 계획서·README·발표자료·대본 초안 작성 | 물리 엔진은 해석해와 비교(오차 표), 모델은 테스트 데이터 정확도와 실제 게임 점수로 확인. 모든 셀을 Colab에서 직접 실행해 결과를 확인함 |

- 직접 이해하고 설명할 수 있도록 확인한 부분: 중점 방식 수식, 로지스틱 회귀의 기울기 H − y 유도, MLP 역전파 순서, 안전 여유 라벨의 의미

## 7. 참고 출처

- 소프트웨어랩 강의자료 3강 Integration and differentiation, 7강 Machine Learning, 8강 Deep learning environment (Colab) — 최기호 교수
- I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016 (다층 신경망, 역전파)
- D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," ICLR 2015 (MLP 갱신 방법)
