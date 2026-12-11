# 한국수어 인사·응답 동작 인식 (Korean Sign Language Action Recognition)

CAU AI & ML 기말 프로젝트: 영상으로 사람의 행동을 인식한다.
영상에서 MediaPipe로 몸(Pose 33점)과 손(Hands 21점 × 2) 키포인트를 뽑는다. 그 키포인트를 1초(30프레임) 조각으로 잘라 PyTorch MLP로 수어 동작 5가지를 분류한다.

## 클래스

| 폴더 이름 (라벨) | 화면 표시 | 동작 (국립국어원 한국수어사전 기준) |
|---|---|---|
| `hello` | 안녕하세요 | 오른손으로 왼팔을 쓸어내린 뒤, 두 주먹을 가슴 앞에서 내림 |
| `thanks` | 감사합니다 | 오른손 날(새끼 쪽)로 왼 손등을 두 번 두드림 |
| `okay` | 괜찮다 | 새끼손가락을 펴서 끝을 턱에 두 번 댐 |
| `no` | 싫다 | 엄지·검지를 펴서 약간 구부려 끝을 턱에 댐 |
| `idle` | 정지 | 수어 없이 손을 내리거나 멈춘 상태 |

`okay`와 `no`는 손이 닿는 위치(턱)가 같고 손 모양만 다르다. 이렇게 어려운 쌍을 일부러 넣었다.

## 환경

- **Python 3.9** (3.9.25에서 확인, Windows 11)
- 설치:

```bash
pip install -r requirements.txt
```

GPU가 없어도 CPU로 학습하고 예측할 수 있다. 데모 영상의 한글 라벨은 Windows 기본 글꼴인 맑은 고딕(`C:/Windows/Fonts/malgunbd.ttf`)으로 그린다. 다른 OS에서는 `scripts/p4_predict.py`의 `FONT_PATH`를 한글 글꼴 경로로 바꾼다.

## 폴더 구조

```
AiML_Final_Project/
├─ README.md
├─ requirements.txt
├─ scripts/
│  ├─ p1_create_raw_keypoints.py  # (영상이 있을 때만) 클립 영상 → 몸·손 키포인트 (.npz)
│  ├─ p1_2_post_processing.py     # 30fps 맞추기, 스무딩, 어깨 기준 정규화 → .npy
│  ├─ p2_create_dataset.py        # 1초 창으로 자르기, 손 특징, 좌우 반전 증강 → 학습/검증 세트
│  ├─ p3_train_mlp.py             # MLP 학습 (seed 5개 → 모델 5개)
│  └─ p4_predict.py               # 테스트 영상 예측 (5개 모델 평균) + 데모 영상
├─ utils/viser_test.py            # 3D 포즈 시각화 (p1_2가 import)
├─ data/
│  ├─ raw_videos/test/test.mp4    # (저장소에 없음) 새 영상으로 데모할 때 여기에 넣는다
│  ├─ data_sources.md             # 학습 데이터 출처 (클래스, 출처명)
│  ├─ raw_keypoints/<클래스>/     # p1 결과: 클립별 키포인트 .npz (34개)
│  ├─ processed/<클래스>/         # p1_2 결과: 몸 키포인트 .npy (다시 실행하면 같은 값으로 덮어씀)
│  ├─ processed_hands/<클래스>/   # p1_2 결과: 손 키포인트 .npy
│  ├─ dataset/                    # p2 결과: X_train, y_train, X_val, y_val, labels.json
│  └─ test_keypoints/test.npz     # 테스트 영상(직접 촬영)의 키포인트
├─ checkpoints/best_mlp_seed{42,0,1,2,3}.pth   # 최종 모델 5개
└─ results/                        # (데모 영상 MP4는 E-class에만 제출)
   ├─ README.md                   # 실험 기록 표
   └─ expNN_*/                    # 실험별 진단·변경·결과·해석, 학습 곡선, 혼동행렬
```

원본 영상과 데모 영상은 개인정보와 저작권 때문에 저장소에 올리지 않았다(`data/raw_videos/` 없음). 키포인트와 라벨만 올렸다.

## 실행 방법

모든 명령은 저장소 맨 위 폴더(`AiML_Final_Project/`)에서 실행한다.

### 1) 저장소만 받아서 재현하기 (재실행 순서 p1_2 → p2 → p3 → p4)

키포인트(`data/raw_keypoints/`, `data/test_keypoints/`)가 이미 들어 있으므로 p1_2부터 실행하면 된다. 영상 없이 p1_2부터 p4까지 모두 실행된다.

```bash
python scripts/p1_2_post_processing.py   # raw_keypoints → processed, processed_hands
python scripts/p2_create_dataset.py      # → data/dataset/ (학습 456개, 검증 60개 창)
python scripts/p3_train_mlp.py           # 학습 명령 → checkpoints/best_mlp_seed*.pth 5개
python scripts/p4_predict.py             # 테스트 키포인트 예측 → 창별 예측·구간 출력
```

| 단계 | 하는 일 | 결과 |
|---|---|---|
| p1_2 | 영상마다 다른 fps를 30fps로 맞춘다. Savitzky-Golay(창 5)로 떨림을 줄인다. 어깨 가운데를 원점으로 옮기고 어깨 너비로 나눠 사람 크기와 위치 차이를 없앤다. 손은 손목 기준 좌표를 어깨 너비로 나눈다. | `data/processed/`, `data/processed_hands/` |
| p2 | 30프레임 창을 15프레임 간격으로 자른다. 특징 68개 = 상체 관절 0–22번의 x, y(46개) + 손 특징 22개(손당 손가락 펴짐 5 + 손 방향 3 + 손바닥 방향 3). 검증 영상은 이름으로 고정한다(`hello_05, idle_04, no_03, okay_03, thanks_01`, 영상 단위 분할). 학습 세트에만 좌우 반전본을 더한다. | `data/dataset/` |
| p3 | 같은 설정으로 seed 42, 0, 1, 2, 3을 써서 모델 5개를 학습한다. 각 모델은 검증 정확도가 가장 높았던 epoch의 가중치를 저장한다. | `checkpoints/best_mlp_seed*.pth` |
| p4 | 테스트 키포인트를 같은 방식으로 전처리한다. 1초 창마다 5개 모델의 확률을 평균한 뒤, 이웃 창 3개로 다수결한다. 창별 예측과 구간 목록을 터미널에 출력한다. | 터미널 출력, `results/demo/test_demo.mp4` |

학습 설정: 입력 `(N, 30, 68)` → Flatten(2040) → Linear 128 → ReLU → Linear 64 → ReLU → Linear 5. Adam(lr 0.001), batch 16, 30 epoch, 클래스 가중치를 넣은 CrossEntropy.

#### 앙상블 (seed 5개 모델의 확률 평균)

처음에는 seed 42로 모델 1개만 학습했다. 하지만 클래스당 사람이 5–8명뿐이라, 데이터가 같아도 seed(가중치 초기값, 배치 순서)만 바꾸면 테스트 결과가 크게 달라졌다.

| 테스트 구간 (1초 창 수) | seed 42 | seed 0 | seed 1 | seed 2 | seed 3 | **앙상블** |
|---|---|---|---|---|---|---|
| 처음 정지 (4) | 4 | 4 | **0** | 4 | 4 | **4** |
| 안녕하세요 (6) | 5 | 6 | 6 | 6 | 6 | **6** |
| 감사합니다 (3) | 3 | 3 | 3 | **0** | 3 | **3** |
| 괜찮다 (2) | 2 | 2 | 2 | 2 | **0** | **2** |
| 싫다 (5) | 5 | 5 | 5 | 5 | 5 | **5** |

- 모델 1개로는 seed마다 서로 다른 동작을 하나씩 틀렸다. 위 표는 같은 데이터·설정으로 따로 돌린 검사 스크립트의 결과라서, 실제 p3 모델과 데이터 순서가 조금 달라 숫자도 조금 다르다. 실제로 p3로 학습한 seed 42 모델 1개는 괜찮다를 싫다로 틀렸다.
- 그래서 p3는 같은 설정으로 seed 42, 0, 1, 2, 3을 써서 모델 5개를 학습한다. p4는 1초 창마다 5개 모델의 softmax 확률을 평균 내서 판정한다. 한 모델이 틀려도 나머지 모델이 바로잡는다.
- 테스트 결과를 보고 seed를 고른 것이 아니다. 미리 정한 5개를 모두 쓰므로 테스트 영상에 맞춘 튜닝이 아니다.
- 5-fold 교차 검증 균형 정확도: 모델 1개 평균 0.770 → 앙상블 **0.791**. 앙상블의 recall은 hello 0.89, idle 0.52, no 0.95, okay 0.78, thanks 0.82.
- seed 42 모델은 앙상블로 바꾸기 전의 단일 모델과 같다. 학습 방식은 그대로이고, 모델 개수만 늘었다.

### 2) 데모 실행 방법

```bash
python scripts/p4_predict.py
```

- **영상 없이 (저장소 그대로):** `data/test_keypoints/test.npz`(제출자가 직접 찍은 테스트 영상의 키포인트)로 예측한다. 창별 예측과 구간 목록을 터미널에 출력한다. 영상 위에 글자를 쓰는 데모 MP4는 원본 영상이 있어야 하므로 만들지 않는다.
- **새 영상으로:** 영상을 `data/raw_videos/test/test.mp4`에 넣고 실행하면 그 영상을 분류한다. p4가 키포인트를 뽑아 `data/test_keypoints/test.npz`에 덮어쓴다(1–2분, 영상이 키포인트보다 새로울 때만). 그리고 `results/demo/test_demo.mp4`를 만든다.
- 데모 영상의 위쪽 띠에 두 줄이 표시된다.
  - **예측: 한국어 라벨 + 확신도** (5개 모델 평균 확률)
  - **정답: 실제 동작** (`p4_predict.py`의 `TRUTH` 표, 동작 사이 구간은 `-`)
- **정답** 줄은 제출자가 찍은 테스트 영상의 구간 기준이다. 다른 영상을 넣으면 `TRUTH` 표를 그 영상에 맞게 고치거나 비워 둔다. 비워 두면 정답이 `-`로 나온다.
- 다른 경로의 영상을 쓰려면 `p4_predict.py`의 `VIDEO_PATH`를 바꾼다.

### 3) (선택) 영상에서 키포인트 다시 뽑기

저장소에는 이미 뽑은 키포인트가 있으므로 이 단계는 필요 없다. 자기 영상으로 학습 데이터를 만들 때만 쓴다. 동작 하나만 담긴 클립 영상을 `data/raw_videos/<클래스>/` 폴더에 mp4로 넣고 실행한다.

```bash
python scripts/p1_create_raw_keypoints.py # data/raw_videos/<클래스>/*.mp4 → data/raw_keypoints/<클래스>/*.npz
```

그다음은 1)과 같다.

## 결과 요약

자세한 실험 과정(진단 → 바꾼 것 → 결과 → 해석)은 [`results/README.md`](results/README.md)와 각 `results/expNN_*/summary.md`에 있다.

| 모델 | 입력 | 검증 정확도 | 검증 균형 정확도 | 5-fold 교차 검증 균형 정확도 |
|---|---|---|---|---|
| 베이스라인 MLP (Exp00, 제공 코드) | 몸 33점 × xyz = 99 | 0.525 (마지막 10 epoch 평균) | 0.588 | — |
| **최종 (seed 5개 앙상블)** | 상체 xy 46 + 손 특징 22 = 68 | **0.967** | **0.974** | **0.791** (모델 1개 평균 0.770) |

- 검증은 클래스당 1명이라 점수가 실제보다 높게 나오기 쉽다. 그래서 검증할 사람을 번갈아 바꾸는 **5-fold 교차 검증**을 함께 본다.
- **테스트 영상** (학습·검증에 쓰지 않은 본인, 직접 촬영, 서서 정면): 정지 → 안녕하세요 → 감사합니다 → 정지 → 괜찮다 → 싫다 → 정지. **5개 동작 모두 정답**이고, 정답 구간 안의 1초 창은 26개 중 25개(96%)가 정답이다.
- 주요 개선:
  - 손 21점 추가와 손 특징(손가락 펴짐, 방향): 괜찮다 0% → 100%
  - 좌우 반전 증강: 왼손잡이 화자 대응
  - 사람 추가: 싫다와 감사합니다
  - seed 5개 앙상블: seed마다 결과가 흔들리던 문제 해결
- 남은 한계:
  - 손이 보이는 정지 자세(교차 검증 idle recall 0.52)
  - 앉아서 무릎에 손을 올린 자세(학습에 없음)
  - 감사합니다의 확신도가 낮음(0.57, 안녕하세요와 혼동)

## 데이터

- **학습:** YouTube의 한국수어 강좌·통역 영상 34클립, 19명. hello 5, thanks 8, okay 5, no 8, idle 8클립. 클래스별 출처명은 [`data/data_sources.md`](data/data_sources.md)에 적었다.
- **테스트:** 직접 촬영한 영상 1개. 학습 영상과 사람·장소·촬영 시점이 모두 다르다. 키포인트만 `data/test_keypoints/`에 올렸다.
- **동작 정의:** [국립국어원 한국수어사전](https://sldict.korean.go.kr)
