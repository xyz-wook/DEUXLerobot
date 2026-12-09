#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mcap>=1.1",
#     "mcap-ros2-support>=0.5",
#     "numpy>=1.24",
#     "opencv-python-headless>=4.8",
#     "pyarrow>=14",
# ]
# ///
"""DEUX MCAP 에피소드 → LeRobot v2.1 데이터셋 변환.

정렬(기준 시계, 보간, 빠진 프레임 채움)은 convert_to_lerobot_v3.py 와 같다. 그 모듈의 plan_episode 를
그대로 쓰고, 여기서는 v2.1 레이아웃으로 쓰는 부분만 담당한다. lerobot 라이브러리 없이 parquet 은 pyarrow,
비디오는 ffmpeg 로 직접 쓴다.

v3 와의 차이:
  - state/action 이 벡터 하나: observation.state[28], action[28]
  - 에피소드별 파일: data/chunk-000/episode_000000.parquet, videos/chunk-000/<key>/episode_000000.mp4
  - meta: info.json · episodes.jsonl · episodes_stats.jsonl · tasks.jsonl
  - episodes_stats 의 이미지 통계는 LeRobot v2.1 compute_stats 와 같은 규칙으로 계산

출력:
  observation.state [28] = arm_l_joint1..7, arm_r_joint1..7, left_hand_motor1..7, right_hand_motor1..7 (rad)
  action            [28] = 같은 순서 (손 명령이 녹화되지 않았으면 팔만 [14])
  observation.images.{ego,left_hand_grasp,left_hand_side,right_hand_grasp,right_hand_side}
  --arm-vel 을 주면 팔 속도를 별도 열로 추가 (state/action 28 은 그대로):
    observation.arm_velocity [14] = /arm/joint_states 의 velocity (rad/s, 왼팔 7 · 오른팔 7)
    action.arm_velocity      [14] = joint_trajectory 의 velocities (rad/s)

--config 로 토픽 설정을 고른다. 기본 config/deux_topics.json 은 촉각 없음(예전 출력 그대로),
config/deux_topics_tactile.json 을 주면 촉각과 팔 관절 토크가 들어간다 (--tactile / --effort 는 단축 옵션):
    observation.tactile.left / .right [762] = 엄지 127점 × (fx,fy,fz) 다음 검지 127점 × (fx,fy,fz), raw count
    observation.tactile_resultant [12]      = 왼엄지·왼검지·오른엄지·오른검지 × (Fx,Fy,Fz) N (합력 레지스터 × 0.1)
    observation.tactile_age_ms [4]          = 붙인 샘플이 프레임 시각보다 얼마나 앞섰는지 (ms)
    observation.arm_effort [14]             = /arm/joint_states effort (Nm)
    tactile/chunk-000/episode_000000.parquet = 50Hz 원본, meta/tactile.json, meta/tactile_qc.jsonl
  프레임 시각마다 센서별로 header.stamp ≤ t 인 최신 샘플을 보간 없이 붙인다. 영점·N 환산·거울 변환은 하지 않는다.

필요: ffmpeg (PATH). 파이썬 패키지는 `uv run` 이 설치한다.
사용:
  uv run convert_to_lerobot_v21.py ~/DeuxDataset/20261103 -o ~/data/lerobot/deux_task_v21 --task "pick up the bread"
  uv run convert_to_lerobot_v21.py <폴더 a> <폴더 b> -o <출력>       # 입력 여러 개
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_to_lerobot_v3 as core  # noqa: E402  정렬 로직은 v3 와 공유

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception as exc:  # noqa: BLE001
    sys.exit(f"[CONV] 의존성 누락 ({exc}) — pip install pyarrow")

log = core.log

V21 = "v2.1"
CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
STATE_GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand")  # 벡터 이어붙이는 순서
CODEC_NAME = {"libsvtav1": "av1", "libx264": "h264"}
DEFAULT_CRF = {"libsvtav1": 30, "libx264": 23}          # svtav1 30 = LeRobot 기본값


# ---------------------------------------------------------------- 벡터 구성
def group_dim(group: str) -> int:
    return core.ARM_DOF if group.endswith("_arm") else core.HAND_DOF


def group_names(group: str) -> list[str]:
    side = group.split("_")[0]
    if group.endswith("_arm"):
        return [f"{core.ARM_PREFIX[side]}joint{i + 1}_rad" for i in range(core.ARM_DOF)]
    return [f"{side}_hand_motor{i + 1}_rad" for i in range(core.HAND_DOF)]


TACTILE_PATH = "tactile/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
TACTILE_POINTS_JSON = Path(__file__).resolve().parent / "tactile" / "pxsr_stddp03b_points.json"
TACTILE_ORDER = [(s, f) for s in ("left", "right") for f in core.TACTILE_SENSORS.values()]   # 4 센서 순서
EFFORT_NAMES = [f"{core.ARM_PREFIX[s]}joint{i + 1}_nm" for s in ("left", "right") for i in range(core.ARM_DOF)]
CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_CONFIG = CONFIG_DIR / "deux_topics.json"     # 촉각 없음. 촉각까지: config/deux_topics_tactile.json


def load_topic_config(path: Path) -> dict:
    """토픽 설정에서 선택 열을 정한다.

    촉각: topics 에 modality 가 observation.tactile.* 인 항목이 있으면 켠다 (토픽 이름은 변환기와 같아야 함).
    팔 관절 토크: "convert": {"arm_effort": true} 이면 켠다 (/arm/joint_states 의 effort 필드라 따로 토픽이 없음).
    """
    if not path.exists() and not path.is_absolute() and (CONFIG_DIR / path.name).exists():
        path = CONFIG_DIR / path.name                      # --config deux_topics_tactile.json 처럼 이름만 줘도 됨
    if not path.exists():
        sys.exit(f"[CONV] 토픽 설정 없음: {path}")
    cfg = json.loads(path.read_text())
    tactile_topics = {t["name"]: t["modality"] for t in cfg.get("topics", [])
                      if str(t.get("modality", "")).startswith("observation.tactile")}
    unknown = set(tactile_topics) - set(core.TACTILE_TOPIC.values())
    if unknown:
        sys.exit(f"[CONV] {path.name}: 변환기가 모르는 촉각 토픽 {sorted(unknown)} (가능: {list(core.TACTILE_TOPIC.values())})")
    return {"path": path, "tactile": bool(tactile_topics),
            "effort": bool(cfg.get("convert", {}).get("arm_effort", False))}


def tactile_names(side: str) -> list[str]:
    return [f"{side}_{f}_p{p + 1:03d}_{a}" for f in core.TACTILE_SENSORS.values()
            for p in range(core.TACTILE_POINTS) for a in ("fx", "fy", "fz")]


def extra_features(tactile: bool, effort: bool) -> dict[str, dict]:
    feats: dict[str, dict] = {}
    if effort:
        feats["observation.arm_effort"] = {"dtype": "float32", "shape": [len(EFFORT_NAMES)], "names": EFFORT_NAMES}
    if tactile:
        for side in ("left", "right"):
            feats[f"observation.tactile.{side}"] = {"dtype": "float32", "shape": [2 * core.TACTILE_POINTS * 3],
                                                    "names": tactile_names(side)}
        feats["observation.tactile_resultant"] = {"dtype": "float32", "shape": [12],
                                                  "names": [f"{s}_{f}_{a}_n" for s, f in TACTILE_ORDER for a in ("fx", "fy", "fz")]}
        feats["observation.tactile_age_ms"] = {"dtype": "float32", "shape": [4],
                                               "names": [f"{s}_{f}_age_ms" for s, f in TACTILE_ORDER]}
    return feats


def extra_columns(plan: dict) -> dict[str, np.ndarray]:
    """plan["extras"] → parquet 에 들어갈 2차원 float32 열 (값은 그대로, 모양만 펼침)."""
    out = {}
    for key, a in plan.get("extras", {}).items():
        out[key] = np.asarray(a, dtype=np.float32).reshape(len(a), -1)
    return out


def write_tactile_stream(path: Path, data: dict, t0: float) -> int:
    """50Hz 원본 촉각을 에피소드 하나에 parquet 하나로. 행 = 센서 메시지 하나, 시간순."""
    rows = []
    for (side, sid), t in sorted(data["tactile"].items()):
        n = len(t["ts"])
        rows.append({"time_s": t["ts"] - t0, "stamp_s": t["ts"], "side": np.array([side] * n),
                     "sensor_id": np.full(n, sid, np.int8), "sequence": t["seq"], "stm_tick_ms": t["tick"],
                     "spi_crc_valid": t["crc"], "distribution_status": t["dstat"], "resultant_status": t["rstat"],
                     "fx_raw": t["fx"], "fy_raw": t["fy"], "fz_raw": t["fz"], "resultant_raw_bytes": t["res"]})
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    order = np.argsort(cat["stamp_s"], kind="stable")
    cat = {k: v[order] for k, v in cat.items()}

    def fixed(a: np.ndarray, typ) -> pa.ListArray:
        offsets = pa.array(np.arange(0, a.size + 1, a.shape[1], dtype=np.int32))
        return pa.ListArray.from_arrays(offsets, pa.array(a.ravel(), type=typ))

    table = pa.table({
        "time_s": pa.array(cat["time_s"], pa.float64()), "stamp_s": pa.array(cat["stamp_s"], pa.float64()),
        "side": pa.array(cat["side"].astype(str)), "sensor_id": pa.array(cat["sensor_id"], pa.int8()),
        "sequence": pa.array(cat["sequence"], pa.int64()), "stm_tick_ms": pa.array(cat["stm_tick_ms"], pa.int64()),
        "spi_crc_valid": pa.array(cat["spi_crc_valid"], pa.bool_()),
        "distribution_status": pa.array(cat["distribution_status"], pa.int16()),
        "resultant_status": pa.array(cat["resultant_status"], pa.int16()),
        "fx_raw": fixed(cat["fx_raw"], pa.int8()), "fy_raw": fixed(cat["fy_raw"], pa.int8()),
        "fz_raw": fixed(cat["fz_raw"], pa.uint8()), "resultant_raw_bytes": fixed(cat["resultant_raw_bytes"], pa.uint8()),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return len(order)


def tactile_meta(fps: int) -> dict:
    points = json.loads(TACTILE_POINTS_JSON.read_text()) if TACTILE_POINTS_JSON.exists() else None
    return {
        "sensor": "PaXini PX6AX-GEN3-DP-M2826-Omega (127 taxels)", "layout": "PXSR-STDDP03B",
        "topics": core.TACTILE_TOPIC, "sensor_id": {str(k): v for k, v in core.TACTILE_SENSORS.items()},
        "frame_match": f"as-of: for each {fps} fps frame time t (ego camera header.stamp grid), the latest sample "
                       "of each sensor with header.stamp <= t, values copied without interpolation; "
                       "tactile streams are included in coverage clipping, so every frame has a sample",
        "clock": "header.stamp (RPi, synced to Thor within ~1 ms). stm_tick_ms runs ~2% slow vs header.stamp: not used for timing",
        "columns": {
            "observation.tactile.{left,right}": "[762] = thumb 127 x (fx,fy,fz) then index 127 x (fx,fy,fz); raw counts "
                                                "(fx,fy int8, fz uint8). Per-point newton scale is not specified by the vendor "
                                                "docs at hand (estimated ~0.018-0.02 N/count from the resultant)",
            "observation.tactile_resultant": "[12] = (left thumb, left index, right thumb, right index) x (Fx,Fy,Fz) in N "
                                             "= resultant_raw_bytes x 0.1 (Fx,Fy as int8, Fz as uint8)",
            "observation.tactile_age_ms": "[4] = same sensor order, frame time minus the attached sample's stamp (ms)",
        },
        "native_stream": {"path": TACTILE_PATH, "rate_hz": 50,
                          "time_s": "stamp minus the episode's frame-0 time (negative = before frame 0, kept for history windows)"},
        "not_applied": ["zero offset / tare (left thumb shows 0<->2 count offsets with the hand open)",
                        "per-point newton conversion", "left->right mirroring", "point deadband: values below 2 counts read 0"],
        "points_mm": points,
    }


ARM_VEL_COLS = {"observation.arm_velocity": ("states", "observation.state"), "action.arm_velocity": ("actions", "action")}
ARM_VEL_NAMES = [f"{core.ARM_PREFIX[s]}joint{i + 1}_rad_s" for s in ("left", "right") for i in range(core.ARM_DOF)]


def stack(src: dict[str, np.ndarray], prefix: str, groups: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([src[f"{prefix}.{g}"] for g in groups], axis=1).astype(np.float32)


# ---------------------------------------------------------------- 통계 (LeRobot v2.1 compute_stats 규칙)
def feature_stats(a: np.ndarray) -> dict[str, list]:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(),
            "mean": a.mean(0).tolist(), "std": a.std(0).tolist(), "count": [int(len(a))]}


def estimate_num_samples(n: int, lo: int = 100, hi: int = 10_000, power: float = 0.75) -> int:
    if n < lo:
        lo = n
    return max(lo, min(int(n ** power), hi))


def downsample(img: np.ndarray, target: int = 150, threshold: int = 300) -> np.ndarray:
    h, w = img.shape[:2]
    if max(w, h) < threshold:
        return img
    f = int(w / target) if w > h else int(h / target)
    return img[::f, ::f]


class ImageStats:
    """샘플 프레임의 채널별 min/max/mean/std (0~1). 프레임을 쌓지 않고 누적합으로 계산."""

    def __init__(self, n_frames: int) -> None:
        n = estimate_num_samples(n_frames)
        self.want = Counter(np.round(np.linspace(0, n_frames - 1, n)).astype(int).tolist())
        self.count = self.npix = 0
        self.sum = np.zeros(3)
        self.sumsq = np.zeros(3)
        self.min = np.full(3, np.inf)
        self.max = np.full(3, -np.inf)

    def add(self, frame_i: int, img: np.ndarray) -> None:
        w = self.want.get(frame_i, 0)
        if not w:
            return
        x = downsample(img).reshape(-1, 3).astype(np.float64) / 255.0
        self.sum += w * x.sum(0)
        self.sumsq += w * (x * x).sum(0)
        self.npix += w * len(x)
        self.min = np.minimum(self.min, x.min(0))
        self.max = np.maximum(self.max, x.max(0))
        self.count += w

    def result(self) -> dict[str, list]:
        mean = self.sum / self.npix
        std = np.sqrt(np.maximum(self.sumsq / self.npix - mean ** 2, 0.0))
        c11 = lambda v: v.reshape(3, 1, 1).tolist()  # noqa: E731
        return {"min": c11(self.min), "max": c11(self.max), "mean": c11(mean), "std": c11(std),
                "count": [self.count]}


# ---------------------------------------------------------------- 비디오
def pick_vcodec(requested: str) -> str:
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                              capture_output=True, text=True).stdout
    candidates = list(CODEC_NAME) if requested == "auto" else [requested]
    for c in candidates:
        if f" {c} " in encoders:
            return c
    sys.exit(f"[CONV] ffmpeg 에 인코더 없음: {candidates} (사용 가능: {list(CODEC_NAME)})")


class VideoWriter:
    """RGB 프레임을 ffmpeg stdin 으로 흘려 mp4 하나를 만듦."""

    def __init__(self, path: Path, shape: tuple, fps: int, vcodec: str, crf: int, gop: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.h, self.w = shape[:2]
        # -g 2: 키프레임 간격 2 (LeRobot 기본값). 학습 중 임의 프레임 접근 시 디코딩 비용을 최소화
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", str(fps),
               "-i", "pipe:0",
               "-c:v", vcodec, "-pix_fmt", "yuv420p", "-g", str(gop), "-crf", str(crf), str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.path, self.count = path, 0

    def write(self, img: np.ndarray) -> None:
        if img.shape[:2] != (self.h, self.w):
            sys.exit(f"[CONV] 해상도 변경 {img.shape[:2]} ≠ {(self.h, self.w)}: {self.path}")
        self.proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            sys.exit(f"[CONV] ffmpeg 실패: {self.path}")


def write_videos(mcap_path: Path, plan: dict, out: Path, ep_idx: int, fps: int,
                 vcodec: str, crf: int, gop: int) -> dict[str, dict]:
    """카메라별 ffmpeg 에 프레임을 격자 순서대로 흘리고 이미지 통계를 반환.
    이미지 메시지 하나가 여러 프레임에 쓰일 수 있음 (드랍 채움)."""
    n = len(plan["grid"])
    chunk = ep_idx // CHUNKS_SIZE
    need: dict[str, dict[int, list[int]]] = {}
    for key, sel in plan["img_sel"].items():
        rev: dict[int, list[int]] = defaultdict(list)
        for frame_i, msg_i in enumerate(sel):
            rev[int(msg_i)].append(frame_i)
        need[key] = rev
    writers = {
        key: VideoWriter(out / VIDEO_PATH.format(episode_chunk=chunk, video_key=f"observation.images.{key}",
                                                 episode_index=ep_idx),
                         plan["cam_shape"][key], fps, vcodec, crf, gop)
        for key in core.CAM_TOPIC
    }
    img_stats = {key: ImageStats(n) for key in core.CAM_TOPIC}
    # 격자 순서 보장: 메시지 순서와 프레임 순서가 어긋나도 pending 에 모았다가 순서대로 내보냄
    pending: dict[str, dict[int, np.ndarray]] = {k: {} for k in core.CAM_TOPIC}
    nxt = {k: 0 for k in core.CAM_TOPIC}
    counters: dict[str, int] = defaultdict(lambda: -1)
    decode = core.Decoders()
    cam_rev = {v: k for k, v in core.CAM_TOPIC.items()}
    with mcap_path.open("rb") as fh:
        for schema, channel, message in core.make_reader(fh).iter_messages(topics=list(core.CAM_TOPIC.values())):
            key = cam_rev[channel.topic]
            counters[key] += 1
            frames = need[key].get(counters[key])
            if not frames:
                continue
            img = plan["pipe"](key, decode(channel, schema, message.data).data)
            for frame_i in frames:
                pending[key][frame_i] = img
            while nxt[key] in pending[key]:
                frame = pending[key].pop(nxt[key])
                writers[key].write(frame)
                img_stats[key].add(nxt[key], frame)
                nxt[key] += 1
    for key, wr in writers.items():
        wr.close()
        if wr.count != n:
            sys.exit(f"[CONV] {key} 비디오 {wr.count}프레임 ≠ parquet {n}프레임 — 정렬 불일치")
    return {f"observation.images.{k}": s.result() for k, s in img_stats.items()}


# ---------------------------------------------------------------- parquet
def list_column(a: np.ndarray) -> pa.ListArray:
    offsets = pa.array(np.arange(0, a.size + 1, a.shape[1], dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, pa.array(a.ravel(), type=pa.float32()))


def write_parquet(path: Path, state: np.ndarray, action: np.ndarray, fps: int,
                  ep_idx: int, global_start: int, task_idx: int,
                  extra: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    n = len(state)
    frame_index = np.arange(n, dtype=np.int64)
    cols = {
        "observation.state": state,
        "action": action,
        **(extra or {}),
        "timestamp": (frame_index / fps).astype(np.float32),   # v2.1: 균일 timeline
        "frame_index": frame_index,
        "episode_index": np.full(n, ep_idx, dtype=np.int64),
        "index": global_start + frame_index,
        "task_index": np.full(n, task_idx, dtype=np.int64),
    }
    table = pa.table({k: (list_column(v) if v.ndim == 2 else pa.array(v)) for k, v in cols.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return cols


# ---------------------------------------------------------------- 메타
def make_info(n_eps: int, n_frames: int, n_tasks: int, fps: int, cam_shape: dict,
              action_groups: tuple[str, ...], vcodec: str, arm_vel: bool = False,
              tactile: bool = False, effort: bool = False) -> dict:
    features: dict[str, dict] = {}
    for key in core.CAM_TOPIC:
        h, w = cam_shape[key][:2]
        features[f"observation.images.{key}"] = {
            "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
            "info": {"video.height": h, "video.width": w, "video.codec": CODEC_NAME[vcodec],
                     "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": fps,
                     "video.channels": 3, "has_audio": False},
        }
    features["observation.state"] = {"dtype": "float32", "shape": [sum(map(group_dim, STATE_GROUPS))],
                                     "names": [n for g in STATE_GROUPS for n in group_names(g)]}
    features["action"] = {"dtype": "float32", "shape": [sum(map(group_dim, action_groups))],
                          "names": [n for g in action_groups for n in group_names(g)]}
    if arm_vel:
        for col in ARM_VEL_COLS:
            features[col] = {"dtype": "float32", "shape": [len(ARM_VEL_NAMES)], "names": list(ARM_VEL_NAMES)}
    features.update(extra_features(tactile, effort))
    features["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for k in ("frame_index", "episode_index", "index", "task_index"):
        features[k] = {"dtype": "int64", "shape": [1], "names": None}
    return {
        "codebase_version": V21,
        "robot_type": "deux",
        "total_episodes": n_eps,
        "total_frames": n_frames,
        "total_tasks": n_tasks,
        "total_videos": n_eps * len(core.CAM_TOPIC),
        "total_chunks": math.ceil(n_eps / CHUNKS_SIZE),
        "chunks_size": CHUNKS_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{n_eps}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        **({"tactile_path": TACTILE_PATH} if tactile else {}),
        "features": features,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="DEUX MCAP → LeRobot v2.1")
    ap.add_argument("inputs", type=Path, nargs="+", help="mcap 파일 또는 에피소드/날짜 디렉토리 (여러 개 가능)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="데이터셋 root")
    ap.add_argument("--task", default=None,
                    help=f"언어 지시문. 미지정 시 bag 의 {core.TASK_TOPIC} 사용, 그것도 없으면 'deux demo'")
    ap.add_argument("--fps", type=int, default=None, help="fps 라벨 오버라이드 (격자는 항상 ego 카메라)")
    ap.add_argument("--clock", choices=["header", "log"], default="header",
                    help="정렬 기준 시각. header=캡처 시각(기본, stamp 없는 토픽은 log 폴백)")
    ap.add_argument("--max-img-dt", type=float, default=0.05, metavar="SEC",
                    help="어느 카메라든 nearest 이미지가 이보다 멀면 그 프레임 제외 (기본 0.05, 0=끔)")
    ap.add_argument("--max-drop", type=float, default=0.05, metavar="RATIO",
                    help="ego 카메라 드랍 비율이 이보다 크면 에피소드 건너뜀 (기본 0.05, 0=끔)")
    ap.add_argument("--hand-unit", choices=["auto", "deg", "rad"], default="auto",
                    help="bag 의 손 관절 단위 (auto=값 범위로 판별). 출력은 항상 rad")
    ap.add_argument("--arm-vel", action="store_true",
                    help="팔 속도를 별도 열로 추가: observation.arm_velocity / action.arm_velocity [14] (rad/s)")
    ap.add_argument("--no-clip", action="store_true", help="소스 커버리지 밖 프레임도 유지(끝값 클램프)")
    ap.add_argument("--no-swap-rb", action="store_true", help="JPEG 를 BGR→RGB 변환 없이 그대로 사용")
    ap.add_argument("--rotate", action="append", default=[], metavar="CAM=DEG",
                    help="카메라 회전 (예: --rotate left_hand_grasp=180). 90/180/270")
    ap.add_argument("--cams", type=Path, default=None, metavar="JSON", help="카메라별 어안 보정 설정")
    ap.add_argument("--max-frames", type=int, default=None, help="에피소드당 프레임 수 제한(디버그)")
    ap.add_argument("--vcodec", default="auto", choices=["auto", *CODEC_NAME],
                    help="auto = libsvtav1 (LeRobot 기본), 없으면 libx264")
    ap.add_argument("--crf", type=int, default=None, help="비디오 품질 (기본 svtav1 30 / x264 23)")
    ap.add_argument("--gop", type=int, default=2, help="키프레임 간격 (기본 2 = LeRobot 과 동일)")
    ap.add_argument("--overwrite", action="store_true", help="출력 디렉토리가 있으면 삭제 후 생성")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, metavar="JSON",
                    help="토픽 설정. 기본 config/deux_topics.json = 촉각 없음. "
                         "촉각·팔 관절 토크까지 넣으려면 config/deux_topics_tactile.json")
    ap.add_argument("--tactile", action="store_true",
                    help="촉각 설정 없이 촉각만 켜는 단축 옵션 (PaXini 촉각 열 + 50Hz 원본 + meta/tactile.json)")
    ap.add_argument("--effort", action="store_true", help="팔 관절 토크만 켜는 단축 옵션: observation.arm_effort [14] (Nm)")
    args = ap.parse_args()
    if args.max_img_dt is not None and args.max_img_dt <= 0:
        args.max_img_dt = None
    cfg = load_topic_config(args.config)
    args.tactile = args.tactile or cfg["tactile"]
    args.effort = args.effort or cfg["effort"]
    log(f"토픽 설정: {cfg['path'].name} → 촉각 {'켬' if args.tactile else '끔'}, 팔 관절 토크 {'켬' if args.effort else '끔'}")

    if shutil.which("ffmpeg") is None:
        sys.exit("[CONV] ffmpeg 가 PATH 에 없음")
    vcodec = pick_vcodec(args.vcodec)
    crf = args.crf if args.crf is not None else DEFAULT_CRF[vcodec]
    mcaps = [p for inp in args.inputs for p in core.find_mcaps(inp)]
    rotate = core.parse_rotate(args.rotate)
    pipe = core.ImagePipeline(core.load_cam_config(args.cams), rotate, swap_rb=not args.no_swap_rb)
    log(f"에피소드 {len(mcaps)}개 / 비디오 {vcodec} crf={crf} gop={args.gop}")

    out = args.output
    if out.exists():
        if not args.overwrite:
            sys.exit(f"[CONV] 출력 존재: {out} (--overwrite 로 덮어쓰기)")
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)

    fps = cam_shape = action_groups = None
    tasks: dict[str, int] = {}
    episodes: list[dict] = []
    ep_stats: list[dict] = []
    tactile_qc: list[dict] = []
    skipped: list[str] = []
    total = 0

    for mcap_path in mcaps:
        plan = core.plan_episode(mcap_path, args, pipe)
        name = mcap_path.parent.name
        if plan.get("tactile_missing"):
            log(f"  건너뜀: 촉각 토픽 없음 {plan['tactile_missing']}")
            skipped.append(name)
            continue
        if args.max_drop and plan["drop_ratio"] > args.max_drop:
            log(f"  건너뜀: 드랍 {plan['drop_ratio'] * 100:.1f}% > --max-drop {args.max_drop * 100:.0f}%")
            skipped.append(name)
            continue
        groups = STATE_GROUPS if plan["has_hand_cmd"] else ("left_arm", "right_arm")
        if fps is None:
            fps, cam_shape, action_groups = plan["fps"], plan["cam_shape"], groups
        elif groups != action_groups or plan["cam_shape"] != cam_shape:
            log(f"  건너뜀: feature 구성이 첫 에피소드와 다름 (action {groups} / 해상도 {plan['cam_shape']})")
            skipped.append(name)
            continue
        elif plan["fps"] != fps:
            log(f"  경고: 이 에피소드 fps={plan['fps']} ≠ 데이터셋 fps={fps} — 라벨은 데이터셋 값으로 기록됨")

        ep_idx = len(episodes)
        task_idx = tasks.setdefault(plan["task"], len(tasks))
        state = stack(plan["states"], "observation.state", STATE_GROUPS)
        action = stack(plan["actions"], "action", action_groups)

        extra = None
        if args.arm_vel:  # 왼팔 7 · 오른팔 7 순서
            extra = {col: stack(plan[src], f"{prefix}", ("left_arm_vel", "right_arm_vel"))
                     for col, (src, prefix) in ARM_VEL_COLS.items()}

        extra = {**(extra or {}), **extra_columns(plan)} or None

        img_stats = write_videos(mcap_path, plan, out, ep_idx, fps, vcodec, crf, args.gop)
        cols = write_parquet(out / DATA_PATH.format(episode_chunk=ep_idx // CHUNKS_SIZE, episode_index=ep_idx),
                             state, action, fps, ep_idx, total, task_idx, extra)
        if args.tactile:
            nmsg = write_tactile_stream(out / TACTILE_PATH.format(episode_chunk=ep_idx // CHUNKS_SIZE, episode_index=ep_idx),
                                        plan["data"], float(plan["grid"][0]))
            tactile_qc.append({"episode_index": ep_idx, "source": name, "native_messages": nmsg, **plan["tactile_qc"]})

        n = len(state)
        episodes.append({"episode_index": ep_idx, "tasks": [plan["task"]], "length": n})
        ep_stats.append({"episode_index": ep_idx,
                         "stats": {**img_stats, **{k: feature_stats(v) for k, v in cols.items()}}})
        total += n
        log(f"  → episode_{ep_idx:06d}  {n}프레임  state{tuple(state.shape)} action{tuple(action.shape)}")

    if not episodes:
        shutil.rmtree(out)
        sys.exit("[CONV] 변환된 에피소드 없음")

    meta = out / "meta"
    write_jsonl(meta / "tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks.items()])
    write_jsonl(meta / "episodes.jsonl", episodes)
    write_jsonl(meta / "episodes_stats.jsonl", ep_stats)
    info = make_info(len(episodes), total, len(tasks), fps, cam_shape, action_groups, vcodec, args.arm_vel,
                     args.tactile, args.effort)
    if args.tactile:
        (meta / "tactile.json").write_text(json.dumps(tactile_meta(fps), indent=1, ensure_ascii=False) + "\n")
        write_jsonl(meta / "tactile_qc.jsonl", tactile_qc)
    (meta / "info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n")

    log(f"완료: {out}  (v2.1, 에피소드 {len(episodes)}, 프레임 {total}, fps {fps}, task {len(tasks)}개)")
    if skipped:
        log(f"건너뛴 에피소드 {len(skipped)}개: {skipped}")


if __name__ == "__main__":
    main()
