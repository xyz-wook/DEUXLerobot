# DEUXLerobot

DEUX 로 수집한 MCAP 에피소드를 LeRobot 데이터셋(v2.1 / v3)으로 바꾸는 도구 모음입니다.

DEUX 의 `episode_recorder` 는 에피소드마다 MCAP 파일 하나를 남깁니다. 이 레포는 그 파일을
학습에 쓸 수 있는 형태로 바꾸는 과정 전체를 다룹니다.

```
MCAP 에피소드 ──▶ 검수 ──▶ LeRobot 변환 ──▶ 점검
               audit_mcap   convert_to_lerobot_v21   check_ds
               bag_to_mp4   convert_to_lerobot_v3
```

MCAP 안에 메시지 스키마가 들어 있어서 **ROS 설치 없이** 동작합니다. `deux_hand_msgs` 같은 커스텀
메시지도 그대로 읽습니다.

## 준비

- Python 3.10 이상, [uv](https://docs.astral.sh/uv/) 권장. 스크립트마다 필요한 패키지가 적혀 있어
  `uv run <스크립트>` 로 실행하면 알아서 설치됩니다.
- `ffmpeg` (PATH). AV1 로 인코딩하려면 `libsvtav1` 이 들어 있는 빌드가 필요합니다.
  확인: `ffmpeg -hide_banner -encoders | grep svtav1`
- v3 변환은 `lerobot>=0.5` 를 씁니다 (uv 가 설치). v2.1 변환은 lerobot 없이 parquet 과 mp4 를 직접 씁니다.

uv 없이 쓰려면:

```bash
pip install mcap mcap-ros2-support numpy opencv-python-headless pyarrow   # v2.1, 검수, 점검
pip install "lerobot>=0.5"                                                # v3 변환
```

## 입력: MCAP 에피소드

레코더가 만드는 폴더 구조를 그대로 넘기면 됩니다. 날짜 폴더를 넘기면 그 안의 에피소드 전부를 변환합니다.

```
DeuxDataset/20261103/
├── deux001_ep0001_152628484/
│   ├── deux001_ep0001_152628484_0.mcap
│   └── metadata.yaml
└── deux001_ep0002_152653134/ ...
```

변환기가 읽는 토픽 (전체 목록과 설명은 [`config/deux_topics.json`](config/deux_topics.json)):

| 역할 | 토픽 | 주기 |
|---|---|---|
| 카메라 5대 (헤드, 양손 grasp · side) | `/camera/image_transformed/compressed`, `/hand/{left,right}/cam{0,1}/compressed` | 약 30 Hz |
| 팔 상태 (관절 14개) | `/arm/joint_states` | 약 100 Hz |
| 손 상태 (모터 7개 × 2) | `/hand/{left,right}/info` | 약 50 Hz |
| 팔 명령 = action | `/arm/deux_arm_controller/joint_trajectory` | 약 100 Hz |
| 손 명령 = action | `/hand/{left,right}/action_joint` | 약 50 Hz |
| 작업 문장 (선택) | `/task/instruction` | 에피소드당 1번 |

## 사용법

### 1. 검수 (변환 전에 쓸 수 있는 에피소드인지 확인)

```bash
uv run audit_mcap.py ~/DeuxDataset/20261103 --jobs 4 --json audit.json
```

에피소드마다 OK / WARN / FAIL 을 냅니다. FAIL(토픽 누락, 카메라 손실 5% 초과, 1초 넘는 공백,
깨진 JPEG, 시계 어긋남)은 변환에서 빼야 합니다.

눈으로 보려면 카메라 영상만 mp4 로 뽑습니다.

```bash
uv run bag_to_mp4.py ~/DeuxDataset/20261103/deux001_ep0001_152628484 --grid
```

### 2-A. LeRobot v2.1 로 변환

```bash
uv run convert_to_lerobot_v21.py ~/DeuxDataset/20261103 \
    -o ~/data/lerobot/deux_task_v21 --task "Bread bag barcode scan" --vcodec libsvtav1
```

- 날짜 폴더를 여러 개 넘기면 한 데이터셋으로 합칩니다. 에피소드 번호는 넘긴 순서대로 이어집니다.
- `observation.state` 와 `action` 이 각각 28차원 벡터 하나입니다.
  순서: 왼팔 7 · 오른팔 7 · 왼손 7 · 오른손 7 (rad).
- GR00T N1.x 처럼 v2.1 을 읽는 학습 코드에 씁니다.

#### 촉각·팔 관절 토크 (선택, v2.1)

토픽 설정이 두 가지입니다. 아무것도 주지 않으면 촉각 없는 기본 설정으로 변환하고, 결과는 예전과 바이트 단위로 같습니다.

| 설정 | 내용 | 쓰는 법 |
|---|---|---|
| `config/deux_topics.json` | 촉각 없음 | 기본값 (`--config` 생략) |
| `config/deux_topics_tactile.json` | 위 + `/hand/{left,right}/tactile` + 팔 관절 토크 | `--config config/deux_topics_tactile.json` |

`/hand/{left,right}/tactile` 이 녹화된 데이터(빨래 개기 등)는 촉각 설정을 주면 PaXini 촉각과 팔 관절 토크가 함께 들어갑니다.

```bash
uv run convert_to_lerobot_v21.py ~/DeuxDataset/20261207 ~/DeuxDataset/20261208 \
    -o ~/data/lerobot/deux_folding_laundry_tactile_v21 --task "Fold the laundry" --vcodec libsvtav1 \
    --config config/deux_topics_tactile.json
```

- 변환기는 설정의 `topics` 에 `observation.tactile.*` 역할이 있으면 촉각을, `"convert": {"arm_effort": true}` 이면 팔 관절 토크를 켭니다.
  촉각 토픽 이름은 변환기가 아는 이름이어야 하고, 다르면 쓰기 전에 멈춥니다.
- `--config` 에는 파일 이름만 줘도 됩니다(`config/` 폴더에서 찾음).
- `--tactile`, `--effort` 는 설정 없이 하나씩 켜는 단축 옵션입니다. 촉각 설정과 결과가 같습니다.

| 열 | 모양 | 내용 |
|---|---|---|
| `observation.tactile.left` / `.right` | [762] | 엄지 127점 × (fx, fy, fz), 이어서 검지 127점 × (fx, fy, fz). raw count |
| `observation.tactile_resultant` | [12] | 왼엄지·왼검지·오른엄지·오른검지 × (Fx, Fy, Fz) [N] = 합력 바이트 × 0.1 |
| `observation.tactile_age_ms` | [4] | 붙인 샘플이 프레임 시각보다 얼마나 앞섰는지 [ms] |
| `observation.arm_effort` | [14] | `/arm/joint_states` effort, 팔 관절 토크 [Nm] (`--effort`) |

- 50 Hz 원본은 `tactile/chunk-000/episode_000000.parquet` 에 따로 남습니다(`time_s` 는 첫 프레임 기준 초, 음수는 첫 프레임 이전).
  0.3초 같은 촉각 창은 여기서 꺼내 씁니다.
- `meta/tactile.json` 에 센서·단위·맞춤 규칙·점 좌표가, `meta/tactile_qc.jsonl` 에 에피소드별 수신율·끊김·CRC·age 가 있습니다.
- 영점(tare), 점별 N 환산, 왼손 거울 변환은 하지 않습니다. raw 를 그대로 두고 학습 쪽 전처리에서 합니다.
- 촉각 토픽이 없는 에피소드는 건너뛰고 로그에 남깁니다.
- 점 좌표는 `tactile/pxsr_stddp03b_points.json` 에서 읽으므로 변환기와 같은 폴더 구성을 유지해야 합니다.
- `observation.arm_effort` 는 Damiao 모터가 상전류로 추정해 보낸 관절 토크를 그대로 옮긴 값입니다(관절 위치처럼 선형 보간).
  `/arm/joint_states` 에는 전류 필드가 따로 없습니다. 이 값은 팔을 버티는 중력 토크까지 포함한 측정값이라
  중력 보상 노드를 켜든 끄든 크기가 비슷합니다(12-09 확인: 끄면 위치 오차만 3~5° 커짐).
  외력만 보려면 URDF 중력 토크를 빼서 씁니다.

### 2-B. LeRobot v3 로 변환

```bash
uv run convert_to_lerobot_v3.py ~/DeuxDataset/20261103 \
    -o ~/data/lerobot/deux_task_v3 --repo-id deux/deux_task --task "Bread bag barcode scan"
```

- 부위별로 feature 가 나뉩니다: `observation.state.{left,right}_{arm,hand}`, `action.{left,right}_{arm,hand}` (각 7).
- 최신 `lerobot` 으로 바로 불러올 수 있습니다.

### 3. 결과 점검

```bash
uv run --with pyarrow --with numpy --with pandas check_ds.py ~/data/lerobot/deux_task_v21
```

v2.1 데이터셋의 구조, 값의 튐, 영상 프레임 수를 확인합니다. `ffprobe` 를 `~/.local/bin/ffprobe` 에서 찾습니다.

## 자주 쓰는 옵션 (두 변환기 공통)

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--task "<문장>"` | bag 의 `/task/instruction` | 언어 지시문. 주면 bag 에 기록된 것보다 우선합니다 |
| `--arm-vel` | 꺼짐 | 팔 속도를 추가합니다. v2.1 은 `observation.arm_velocity` / `action.arm_velocity` [14] 열, v3 는 `*_arm_vel` feature |
| `--clock header\|log` | `header` | 정렬 기준 시각. `header.stamp` 가 없는 토픽(팔 명령)은 수신 시각을 씁니다 |
| `--max-drop 0.05` | 0.05 | 헤드 카메라 프레임 손실이 이 비율을 넘는 에피소드는 건너뜁니다 |
| `--max-img-dt 0.05` | 0.05 s | 가장 가까운 이미지가 이보다 멀면 그 프레임을 뺍니다 |
| `--rotate CAM=DEG` | 없음 | 카메라 회전 (90 / 180 / 270) |
| `--cams <json>` | 없음 | 손 카메라 어안 보정 설정 |
| `--overwrite` | 꺼짐 | 출력 폴더가 있으면 지우고 다시 만듭니다 |
| `--config <json>` | `config/deux_topics.json` | (v2.1 만) 토픽 설정. `config/deux_topics_tactile.json` 이면 촉각·팔 관절 토크를 넣습니다 |
| `--tactile` | 꺼짐 | (v2.1 만) 촉각만 켜는 단축 옵션: PaXini 촉각 열, 50 Hz 원본, `meta/tactile.json` |
| `--effort` | 꺼짐 | (v2.1 만) 팔 관절 토크만 켜는 단축 옵션: `observation.arm_effort` [14] (Nm) |

## 변환 방식

- **기준 시계는 헤드 카메라입니다.** 헤드 카메라 프레임이 타임라인(30 Hz 격자)을 정하고, 나머지 스트림을 그 격자에 맞춥니다.
- **상태와 액션은 선형 보간, 이미지는 가장 가까운 프레임**을 씁니다.
- **프레임이 빠진 자리는 채웁니다.** LeRobot 은 `timestamp = index / fps` 로 시간을 저장하므로, 빠진 프레임을
  그냥 없애면 그 뒤가 전부 앞당겨집니다. 빠진 자리에는 직전 이미지를 반복하고 상태·액션은 보간합니다.
- **프레임 레이트는 공백을 뺀 간격의 평균으로 추정합니다.** 간격의 중앙값은 실제보다 높게 나옵니다.
- **action 은 운영자 입력이 아니라 하드웨어 직전의 명령입니다.** 팔은 관절 목표 위치, 손은 모터 목표 7개입니다.
  학습된 정책이 같은 자리에 같은 형태로 명령을 보낼 수 있게 하기 위해서입니다.
- **촉각은 보간하지 않고 프레임 시각 이전의 가장 최근 샘플을 붙입니다.** 센서마다 `header.stamp ≤ 프레임 시각` 인 샘플을
  그대로 씁니다. 실행할 때 로봇은 과거 샘플만 알 수 있으므로, 미래 샘플이 학습에 섞이지 않게 하기 위해서입니다.
  촉각 스트림도 커버리지 클리핑에 들어가서 모든 프레임에 샘플이 있습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `convert_to_lerobot_v21.py` | MCAP → LeRobot v2.1 |
| `convert_to_lerobot_v3.py` | MCAP → LeRobot v3. 정렬 로직의 본체 (v2.1 변환기와 검수 도구가 이 모듈을 불러 씁니다) |
| `audit_mcap.py` | 변환 전 에피소드 검수 |
| `bag_to_mp4.py` | 카메라 토픽을 mp4 로 (리뷰용) |
| `check_ds.py` | 변환한 v2.1 데이터셋 점검 |
| `config/deux_topics.json` | 레코더가 기록하는 토픽 목록과 역할. v2.1 변환기의 기본 설정 (촉각 없음) |
| `config/deux_topics_tactile.json` | 위 + PaXini 촉각 토픽 + 팔 관절 토크. `--config` 로 주면 촉각까지 변환 |
| `tactile/pxsr_stddp03b_points.json` | PaXini GEN3 DP-M2826 127점 좌표 (mm, 제조사 시트 PXSR-STDDP03B). `--tactile` 이 `meta/tactile.json` 에 넣습니다 |

스크립트들은 같은 폴더에 두고 실행해야 합니다 (`convert_to_lerobot_v3.py` 를 서로 불러 씁니다).
