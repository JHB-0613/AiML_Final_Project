# 한국수어 인사·응답 동작 인식 (Korean Sign Language Action Recognition)

CAU AI & ML 기말 프로젝트 — 영상 기반 사람 행동 인식.
영상에서 MediaPipe BlazePose로 3D 키포인트(33점)를 뽑고, 1초(30프레임) 단위 조각으로 잘라 PyTorch 분류기로 수어 동작을 분류한다.

## 클래스

| 클래스 | 동작 (국립국어원 한국수어사전 기준) |
|---|---|
| 안녕하세요 | 오른손으로 왼팔을 쓸어내린 뒤, 두 주먹을 가슴 앞에서 내림 |
| 감사합니다 | 오른손 날(새끼 쪽)로 왼 손등을 두 번 두드림 |
| 괜찮아요 | 새끼손가락을 펴서 끝을 턱에 두 번 댐 |
| 싫어요 | 엄지·검지를 펴서 약간 구부려 끝을 턱에 댐 |
| 가만히 있음 | 수어 없이 손을 내리거나 멈춘 상태 |

괜찮아요 ↔ 싫어요는 위치(턱)가 같고 손 모양만 다른 쌍으로, 몸 키포인트만으로 어디까지 구분되는지 보기 위해 일부러 넣었다.

## 환경

- Python 3.9 (3.9.25에서 확인)
- 설치

```bash
pip install -r requirements.txt
```

GPU가 없어도 CPU로 학습·예측된다.

## 폴더 구조

```
AiML_Final_Project/
├─ README.md
├─ requirements.txt
├─ scripts/
│  ├─ p1_create_raw_keypoints.py   # 영상 → 3D 키포인트 (.npz)
│  ├─ p1_2_post_processing.py      # 키포인트 후처리 (.npy, Unity용 .csv)
│  ├─ p2_create_dataset.py         # 클래스 폴더 → 학습/검증 데이터셋
│  ├─ p3_train_mlp.py              # 베이스라인 MLP 학습
│  └─ p4_predict.py                # 새 영상 키포인트 → 동작 예측 + Viser 시각화
├─ utils/
│  └─ viser_test.py                # 3D 포즈 시각화 (Viser)
├─ data/
│  ├─ raw_keypoints/<클래스>/      # 학습용 키포인트 (클래스 폴더 이름 = 라벨)
│  ├─ test_keypoints/<클래스>/     # 테스트용 키포인트 (학습에 쓰지 않은 사람)
│  └─ dataset/                     # p2 결과 (labels.json 포함)
├─ checkpoints/best_mlp.pth        # 검증 정확도가 가장 높았던 모델 가중치
└─ results/                        # 정확도, 혼동행렬 그림
```

원본 영상(`data/raw_videos/`)은 개인정보·저작권 때문에 저장소에 올리지 않는다. 키포인트 파일만 올린다.

## 실행 방법

모든 명령은 프로젝트 맨 위 폴더(`AiML_Final_Project/`)에서 실행한다.

### 저장소만 받아서 재현하기 (영상 없이)

저장소에 이미 키포인트가 들어 있으므로 2단계부터 실행하면 된다.

```bash
python scripts/p2_create_dataset.py   # data/raw_keypoints/<클래스>/ → data/dataset/
python scripts/p3_train_mlp.py        # data/dataset/ → checkpoints/best_mlp.pth
python scripts/p4_predict.py          # 테스트 키포인트 하나를 예측
```

- `p2`: 클래스 폴더 이름을 알파벳/가나다 순으로 정렬해 0, 1, 2, … 라벨을 붙이고 `data/dataset/labels.json`에 저장한다. 학습/검증은 **영상 단위**로 나눈다 (검증 비율 0.2, 시드 42). 각 영상은 30프레임 창을 15프레임 간격으로 잘라 `(N, 30, 99)` 배열이 된다.
- `p3`: 배치 16, 에폭 30, 학습률 0.001로 학습하고, 검증 정확도가 가장 높았던 순간의 가중치를 `checkpoints/best_mlp.pth`에 저장한다.
- `p4`: `INPUT_PATH`(파일 위쪽)에 지정한 키포인트 파일을 조각마다 예측한 뒤 확률을 평균 내서 최종 동작을 고른다. 결과를 터미널에 출력하고, Viser 서버를 띄워 브라우저에서 3D 포즈와 예측 라벨을 보여준다. 주소는 터미널에 나오는 Viser 로그의 주소(기본 http://localhost:8080)를 연다. 종료는 Ctrl+C.

### 처음부터 (영상에서 키포인트 뽑기)

```bash
python scripts/p1_create_raw_keypoints.py   # 영상 → data/raw_keypoints/*.npz
python scripts/p1_2_post_processing.py      # data/raw_keypoints/*.npz → data/processed/
```

- `p1`: `main()`의 `url_list`(YouTube 주소) 또는 `local_videos`(`data/raw_videos/`에 넣은 mp4 이름)를 바꿔서 쓴다. 결과 `.npz`는 `data/raw_keypoints/`에 바로 저장되므로, 학습에 쓰려면 알맞은 클래스 폴더(`data/raw_keypoints/<클래스>/`)로 옮긴다.
- `p1_2`: `data/raw_keypoints/` 바로 아래의 `.npz`만 처리해 `data/processed/`에 저장한다.

## 결과

> TODO: 베이스라인 MLP 정확도, 혼동행렬(`results/`), 개선 모델과의 비교를 채운다.

## 데모

> TODO: 데모 영상 링크와 실행 방법을 채운다.

## 데이터 출처

- 학습: YouTube 한국수어 강좌·수어 통역 영상에서 추출한 키포인트 (원본 영상은 포함하지 않음)
- 테스트: 직접 촬영한 영상에서 추출한 키포인트 (학습 영상과 사람·장소·촬영 시점이 모두 다름)
- 동작 정의: [국립국어원 한국수어사전](https://sldict.korean.go.kr)
