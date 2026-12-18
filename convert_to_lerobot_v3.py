#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "lerobot>=0.5",
#     "mcap>=1.1",
#     "mcap-ros2-support>=0.5",
#     "numpy>=1.24",
#     "opencv-python-headless>=4.8",
# ]
# ///
"""DEUX MCAP 에피소드 → LeRobot v3 데이터셋 변환.

MCAP 에 메시지 스키마가 들어 있어 ROS 설치 없이 동작한다 (커스텀 메시지 포함).

정렬 방식:
  - 기준 시계 = 헤드(ego) 카메라. 그 프레임이 격자를 정하고, fps 는 프레임 간격에서 추정한다.
  - 정렬 기준 시각 = header.stamp (기본). stamp 가 비어 있는 토픽(팔 명령)은 수신 시각(log_time)을 쓴다.
  - 상태·액션은 선형 보간, 이미지는 가장 가까운 프레임.
  - 카메라 프레임이 빠진 자리는 채워서 timeline 을 균일하게 유지한다.

출력 feature:
  observation.images.{ego,left_hand_grasp,left_hand_side,right_hand_grasp,right_hand_side}
  observation.state.{left_arm,right_arm}   (7, rad)   ← /arm/joint_states
  observation.state.{left_hand,right_hand} (7, rad)   ← /hand/{left,right}/info
  action.{left_arm,right_arm}              (7, rad)   ← /arm/deux_arm_controller/joint_trajectory
  action.{left_hand,right_hand}            (7, rad)   ← /hand/{left,right}/action_joint (녹화된 경우에만)
  --arm-vel 을 주면 팔 속도도 추가:
  observation.state.{left_arm,right_arm}_vel (7, rad/s) ← /arm/joint_states 의 velocity
  action.{left_arm,right_arm}_vel            (7, rad/s) ← joint_trajectory 의 velocities

손 관절은 항상 rad 로 내보낸다. deg 로 녹화된 에피소드는 값 범위로 판별해 변환한다 (--hand-unit 으로 강제 가능).

사용:
  uv run convert_to_lerobot_v3.py ~/DeuxDataset/20261103 -o ~/data/lerobot/deux_task_v3 --task "pick up the cup"
  uv run convert_to_lerobot_v3.py <에피소드 폴더> -o <출력>          # 에피소드 하나만
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import cv2
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
except Exception as exc:  # noqa: BLE001
    sys.exit(f"[CONV] 의존성 누락 ({exc}) — pip install mcap mcap-ros2-support opencv-python")

# ---------------------------------------------------------------- 토픽 매핑
CAM_TOPIC = {
    "ego": "/camera/image_transformed/compressed",   # 노드에서 이미 180° 회전됨 → --rotate ego 불필요
    "left_hand_grasp": "/hand/left/cam0/compressed",
    "left_hand_side": "/hand/left/cam1/compressed",
    "right_hand_grasp": "/hand/right/cam0/compressed",
    "right_hand_side": "/hand/right/cam1/compressed",
}
MASTER_CAM = "ego"                                    # 격자를 정하는 카메라
TRAJ_TOPIC = "/arm/deux_arm_controller/joint_trajectory"
ARM_STATE_TOPIC = "/arm/joint_states"
HAND_INFO_TOPIC = {"left": "/hand/left/info", "right": "/hand/right/info"}
HAND_CMD_TOPIC = {"left": "/hand/left/action_joint", "right": "/hand/right/action_joint"}
TASK_TOPIC = "/task/instruction"
TACTILE_TOPIC = {"left": "/hand/left/tactile", "right": "/hand/right/tactile"}
TACTILE_SENSORS = {1: "thumb", 2: "index"}            # deux_hand TactileData.sensor_id
TACTILE_POINTS = 127                                  # PaXini PX6AX-GEN3-DP-M2826-Omega
ARM_PREFIX = {"left": "arm_l_", "right": "arm_r_"}
ARM_DOF = 7
HAND_DOF = 7
RAD_LIMIT = 2 * math.pi * 1.05        # rad 관절값은 이보다 클 수 없음 → 넘으면 deg 로 판정


def log(msg: str) -> None:
    print(f"[CONV] {msg}", flush=True)


# ---------------------------------------------------------------- mcap 판독
class Decoders:
    """schema_id → ros2 디코더 캐시."""

    def __init__(self) -> None:
        self._factory = DecoderFactory()
        self._cache: dict[int, object] = {}

    def __call__(self, channel, schema, data: bytes):
        dec = self._cache.get(schema.id)
        if dec is None:
            dec = self._factory.decoder_for(channel.message_encoding, schema)
            if dec is None:
                sys.exit(f"[CONV] 디코딩 불가: {schema.name} ({channel.message_encoding}/{schema.encoding})")
            self._cache[schema.id] = dec
        return dec(data)


def stamp_of(msg, decoded, clock: str) -> float:
    """정렬 기준 시각(초). header 모드에서도 stamp 가 비어 있으면 수신 시각으로 폴백."""
    if clock == "header":
        h = getattr(decoded, "header", None)
        if h is not None and (h.stamp.sec or h.stamp.nanosec):
            return h.stamp.sec + h.stamp.nanosec / 1e9
    return msg.log_time / 1e9


ROTATE_CODE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
EPS = 1e-9


def parse_rotate(items: list[str]) -> dict[str, int]:
    """--rotate left_hand_grasp=180 형태 파싱."""
    out: dict[str, int] = {}
    for item in items:
        key, _, deg = item.partition("=")
        if key not in CAM_TOPIC or not deg.isdigit() or int(deg) not in ROTATE_CODE:
            sys.exit(f"[CONV] --rotate 형식 오류: {item} (키={list(CAM_TOPIC)}, 각도=90/180/270)")
        out[key] = int(deg)
    return out


# ---------------------------------------------------------------- 어안 왜곡 보정
# 좌표계: 카메라가 +z 를 보고 x=오른쪽, y=아래. 가상 카메라를 R 로 돌려 원하는 방향을 겨눈 뒤
# 그 방향의 광선을 소스 어안 모델로 되쏘아 (u,v) 를 구하는 inverse mapping.
def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def output_rays(proj: str, fov_deg: float, size: tuple[int, int]) -> np.ndarray:
    """출력 영상 각 픽셀이 바라보는 단위 방향벡터 (h, w, 3)."""
    w, h = size
    fov = np.deg2rad(fov_deg)
    j, i = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    if proj == "rectilinear":
        if fov_deg >= 180:
            sys.exit("[CONV] rectilinear 투영은 180° 미만만 가능 (222° 전체는 원근투영 불가)")
        unit = np.tan(fov / 2) / (w / 2)  # 픽셀당 상평면 단위
        x, y = (j - w / 2 + 0.5) * unit, (i - h / 2 + 0.5) * unit
        d = np.stack([x, y, np.ones_like(x)], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    if proj == "stereographic":
        k = 2 * np.tan(fov / 4)  # θ → 2 tan(θ/2)
    elif proj == "equidistant":
        k = fov / 2  # θ 자체 (피시아이 그대로, 중앙만 크롭)
    else:
        sys.exit(f"[CONV] 알 수 없는 투영: {proj} (rectilinear/stereographic/equidistant)")
    unit = k / (w / 2)
    x, y = (j - w / 2 + 0.5) * unit, (i - h / 2 + 0.5) * unit
    rho = np.hypot(x, y)
    theta = 2 * np.arctan(rho / 2) if proj == "stereographic" else rho
    sin_t = np.sin(theta)
    safe = np.maximum(rho, EPS)
    return np.stack([x / safe * sin_t, y / safe * sin_t, np.cos(theta)], axis=-1)


def project_to_source(model: dict, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """방향벡터 → 소스 어안 픽셀좌표. 시야 밖은 -1 (remap 시 검정)."""
    theta = np.arccos(np.clip(dirs[..., 2], -1.0, 1.0))
    rho = np.hypot(dirs[..., 0], dirs[..., 1])
    safe = np.maximum(rho, EPS)
    ux, uy = dirs[..., 0] / safe, dirs[..., 1] / safe

    outside = theta > model["theta_max"]

    if model["type"] == "omnidir":
        # OpenCV omnidir (Mei 통합 구면 모델): 단위구 투영 → 중심을 xi 만큼 이동 → 원근투영
        xi = model["xi"]
        z = dirs[..., 2]
        denom = z + xi
        # 단사(injective) 조건: cosθ > -1/xi. 이 밖은 접힘이 생겨 사용 불가
        outside = outside | (denom <= EPS) | (z <= -1.0 / xi if xi > 0 else z <= 0)
        denom = np.where(np.abs(denom) < EPS, EPS, denom)
        x, y = dirs[..., 0] / denom, dirs[..., 1] / denom
        k1, k2, p1, p2 = model["D"]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        u = model["fx"] * xd + model["s"] * yd + model["cx"]
        v = model["fy"] * yd + model["cy"]
        return (np.where(outside, -1.0, u).astype(np.float32),
                np.where(outside, -1.0, v).astype(np.float32))

    if model["type"] == "equidistant":  # r = f·θ
        ru = rv = model["f"] * theta
    elif model["type"] == "kb":  # OpenCV fisheye (Kannala-Brandt)
        k1, k2, k3, k4 = model["D"]
        t2 = theta * theta
        td = theta * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        ru, rv = model["fx"] * td, model["fy"] * td
    else:
        sys.exit(f"[CONV] 알 수 없는 어안 모델: {model['type']} (equidistant/kb/omnidir)")

    u = model["cx"] + ru * ux
    v = model["cy"] + rv * uy
    return np.where(outside, -1.0, u).astype(np.float32), np.where(outside, -1.0, v).astype(np.float32)


def model_theta_limit(model: dict) -> float:
    """모델의 r(θ) 가 단조 증가하는 최대 θ (rad).

    보정 다항식은 캘리브 범위 밖에서 꺾일 수 있음. 꺾인 뒤에는 큰 θ 가 작은 r 로
    가므로(폴드) 화면 바깥쪽에 안쪽 영상이 겹쳐 찍힘 → 그 구간은 잘라냄.
    """
    th = np.linspace(0.0, np.pi, 4000)
    if model["type"] == "omnidir":
        denom = np.cos(th) + model["xi"]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(np.abs(denom) < EPS, np.inf, np.sin(th) / denom)
        k1, k2 = model["D"][0], model["D"][1]
        r2 = x * x
        r = model["fx"] * x * (1 + k1 * r2 + k2 * r2 * r2)
    elif model["type"] == "kb":
        k1, k2, k3, k4 = model["D"]
        t2 = th * th
        r = model["fx"] * th * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
    else:
        return np.pi
    bad = ~np.isfinite(r)
    if bad.any():
        r = r[: int(np.argmax(bad))]
        th = th[: len(r)]
    drop = np.diff(r) <= 0
    return float(th[int(np.argmax(drop))]) if drop.any() else float(th[-1])


def build_undistort(cfg: dict) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """카메라 설정 → (map_x, map_y, (h, w))."""
    size = tuple(cfg.get("size", [256, 256]))
    fov_src = float(cfg.get("fov_src", 222.0))
    model = {
        "type": cfg.get("model", "equidistant"),
        "cx": float(cfg["cx"]),
        "cy": float(cfg["cy"]),
        "theta_max": np.deg2rad(float(cfg.get("theta_max", fov_src / 2))),
    }
    if model["type"] == "equidistant":
        if "f" in cfg:
            model["f"] = float(cfg["f"])
        elif "radius" in cfg:
            model["f"] = float(cfg["radius"]) / np.deg2rad(fov_src / 2)
        else:
            sys.exit("[CONV] equidistant 모델에는 f 또는 radius 필요")
    else:
        model["fx"], model["fy"] = float(cfg["fx"]), float(cfg["fy"])
        model["D"] = [float(x) for x in cfg["D"]]
        if model["type"] == "omnidir":
            model["xi"] = float(cfg["xi"])
            model["s"] = float(cfg.get("s", 0.0))

    limit = model_theta_limit(model)
    if limit < model["theta_max"]:
        log(f"  주의: 보정 다항식이 θ={np.degrees(limit):.1f}° 에서 꺾여 "
            f"theta_max {np.degrees(model['theta_max']):.0f}° → {np.degrees(limit):.1f}° 로 제한 "
            f"(그 밖은 폴드되어 안쪽 영상이 겹침)")
        model["theta_max"] = limit

    dirs = output_rays(cfg.get("proj", "rectilinear"), float(cfg.get("fov", 120.0)), size)
    rot = rotation_matrix(*(float(cfg.get(k, 0.0)) for k in ("yaw", "pitch", "roll")))
    dirs = dirs @ rot.T
    map_x, map_y = project_to_source(model, dirs)
    return map_x, map_y, (size[1], size[0])


def load_cam_config(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    cfg = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}
    unknown = set(cfg) - set(CAM_TOPIC)
    if unknown:
        sys.exit(f"[CONV] 카메라 설정에 알 수 없는 키: {unknown} (가능: {list(CAM_TOPIC)})")
    return cfg


class ImagePipeline:
    """JPEG → (선택) 어안 보정 → (선택) 회전 → RGB."""

    def __init__(self, cams: dict[str, dict], rotate: dict[str, int], swap_rb: bool = True) -> None:
        self.rotate, self.swap_rb = rotate, swap_rb
        self.maps = {}
        for key, cfg in cams.items():
            map_x, map_y, shape = build_undistort(cfg)
            self.maps[key] = (map_x, map_y)
            log(f"  {key:17s} 보정 {cfg.get('proj', 'rectilinear')} fov={cfg.get('fov', 120)}° "
                f"yaw={cfg.get('yaw', 0)} pitch={cfg.get('pitch', 0)} → {shape[1]}x{shape[0]}")

    def __call__(self, key: str, data: bytes) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("JPEG 디코딩 실패")
        if key in self.maps:
            img = cv2.remap(img, *self.maps[key], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rot = self.rotate.get(key, 0)
        if rot:
            img = cv2.rotate(img, ROTATE_CODE[rot])
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if self.swap_rb else img


def find_mcaps(path: Path) -> list[Path]:
    if path.is_file() and path.suffix == ".mcap":
        return [path]
    if path.is_dir():
        found = sorted(path.rglob("*.mcap"))
        if found:
            return found
    sys.exit(f"[CONV] mcap 없음: {path}")


def scan(mcap_path: Path, clock: str, pipe: "ImagePipeline", tactile: bool = False, effort: bool = False) -> dict:
    """1-pass: 타임스탬프 + 상태/액션 값 수집 (이미지는 stamp 만, 페이로드 디코딩은 해상도 확인용 1장)."""
    decode = Decoders()
    cam_topics = set(CAM_TOPIC.values())
    out: dict = {
        "traj_ts": [],
        "traj_pos": [],
        "traj_vel": [],
        "traj_names": None,
        "arm_ts": [],
        "arm_pos": [],
        "arm_vel": [],
        "arm_eff": [],
        "tactile": {},
        "arm_names": None,
        "hand": {s: {"ts": [], "val": []} for s in ("left", "right")},
        "hand_cmd": {s: {"ts": [], "val": []} for s in ("left", "right")},
        "cam_ts": defaultdict(list),
        "cam_shape": {},
        "task": [],
    }
    hand_info_rev = {v: k for k, v in HAND_INFO_TOPIC.items()}
    hand_cmd_rev = {v: k for k, v in HAND_CMD_TOPIC.items()}
    cam_rev = {v: k for k, v in CAM_TOPIC.items()}
    tac_rev = {v: k for k, v in TACTILE_TOPIC.items()} if tactile else {}

    with mcap_path.open("rb") as fh:
        for schema, channel, message in make_reader(fh).iter_messages():
            topic = channel.topic
            if topic in cam_topics:
                key = cam_rev[topic]
                # header 모드는 stamp 를 읽기 위해 매 메시지를 디코딩
                need_decode = clock == "header" or key not in out["cam_shape"]
                dec = decode(channel, schema, message.data) if need_decode else None
                if key not in out["cam_shape"]:  # 해상도 확인용 1장만 실제 디코딩
                    out["cam_shape"][key] = pipe(key, dec.data).shape
                out["cam_ts"][key].append(stamp_of(message, dec, clock))
                continue

            if topic == TRAJ_TOPIC:
                dec = decode(channel, schema, message.data)
                if not dec.points:
                    continue
                names = tuple(dec.joint_names)
                if out["traj_names"] is None:
                    out["traj_names"] = names
                elif names != out["traj_names"]:
                    sys.exit(f"[CONV] {TRAJ_TOPIC} joint_names 순서가 중간에 바뀜")
                out["traj_ts"].append(stamp_of(message, dec, clock))
                out["traj_pos"].append(list(dec.points[0].positions))
                # 속도가 없는(길이가 다른) 메시지는 NaN 행 — --arm-vel 일 때만 검사
                vel = list(dec.points[0].velocities)
                out["traj_vel"].append(vel if len(vel) == len(names) else [np.nan] * len(names))
            elif topic == ARM_STATE_TOPIC:
                dec = decode(channel, schema, message.data)
                names = tuple(dec.name)
                if out["arm_names"] is None:
                    out["arm_names"] = names
                elif names != out["arm_names"]:
                    sys.exit(f"[CONV] {ARM_STATE_TOPIC} name 순서가 중간에 바뀜")
                out["arm_ts"].append(stamp_of(message, dec, clock))
                out["arm_pos"].append(list(dec.position))
                vel = list(dec.velocity)
                out["arm_vel"].append(vel if len(vel) == len(names) else [np.nan] * len(names))
                if effort:
                    eff = list(dec.effort)
                    out["arm_eff"].append(eff if len(eff) == len(names) else [np.nan] * len(names))
            elif topic in tac_rev:
                dec = decode(channel, schema, message.data)
                if int(dec.point_count) != TACTILE_POINTS or len(dec.fz_raw) != TACTILE_POINTS:
                    sys.exit(f"[CONV] {topic} point_count {dec.point_count} (기대 {TACTILE_POINTS})")
                t = out["tactile"].setdefault((tac_rev[topic], int(dec.sensor_id)), defaultdict(list))
                t["ts"].append(stamp_of(message, dec, clock))
                t["frame_id"].append(dec.header.frame_id)
                t["seq"].append(int(dec.sequence))
                t["tick"].append(int(dec.stm_tick_ms))
                t["crc"].append(bool(dec.spi_crc_valid))
                t["dstat"].append(int(dec.distribution_status))
                t["rstat"].append(int(dec.resultant_status))
                t["fx"].append(np.asarray(dec.fx_raw, dtype=np.int16).astype(np.int8))
                t["fy"].append(np.asarray(dec.fy_raw, dtype=np.int16).astype(np.int8))
                t["fz"].append(np.frombuffer(bytes(dec.fz_raw), dtype=np.uint8))
                t["res"].append(np.frombuffer(bytes(dec.resultant_raw_bytes), dtype=np.uint8))
            elif topic in hand_info_rev or topic in hand_cmd_rev:
                dec = decode(channel, schema, message.data)
                bucket = (
                    out["hand"][hand_info_rev[topic]]
                    if topic in hand_info_rev
                    else out["hand_cmd"][hand_cmd_rev[topic]]
                )
                bucket["ts"].append(stamp_of(message, dec, clock))
                # 구버전 녹화는 필드명이 degree
                bucket["val"].append([m.rad if hasattr(m, "rad") else m.degree for m in dec.motors])
            elif topic == TASK_TOPIC:
                dec = decode(channel, schema, message.data)
                if dec.data and dec.data not in out["task"]:
                    out["task"].append(dec.data)

    for key in ("traj_ts", "traj_pos", "traj_vel", "arm_ts", "arm_pos", "arm_vel"):
        out[key] = np.asarray(out[key], dtype=np.float64)
    for group in ("hand", "hand_cmd"):
        for side in ("left", "right"):
            out[group][side]["ts"] = np.asarray(out[group][side]["ts"], dtype=np.float64)
            out[group][side]["val"] = np.asarray(out[group][side]["val"], dtype=np.float64)
    for key in out["cam_ts"]:
        # 이미지 인덱스는 2-pass 에서 파일 내 메시지 순서와 1:1 이어야 하므로 정렬하지 않음
        ts = np.asarray(out["cam_ts"][key], dtype=np.float64)
        if len(ts) > 1 and (np.diff(ts) < 0).any():
            log(f"  경고: {CAM_TOPIC[key]} 타임스탬프가 단조 증가하지 않음 — nearest 정렬이 부정확할 수 있음")
        out["cam_ts"][key] = ts

    # 보간 대상 스트림은 시간순 정렬 보장 (np.interp 전제)
    order = np.argsort(out["traj_ts"], kind="stable")
    out["traj_ts"], out["traj_pos"], out["traj_vel"] = out["traj_ts"][order], out["traj_pos"][order], out["traj_vel"][order]
    order = np.argsort(out["arm_ts"], kind="stable")
    out["arm_ts"], out["arm_pos"], out["arm_vel"] = out["arm_ts"][order], out["arm_pos"][order], out["arm_vel"][order]
    if effort and len(out["arm_eff"]):
        out["arm_eff"] = np.asarray(out["arm_eff"], dtype=np.float64)[order]
    for key, t in out["tactile"].items():
        order = np.argsort(np.asarray(t["ts"]), kind="stable")
        arrays = {"ts": np.float64, "seq": np.int64, "tick": np.int64, "crc": bool, "dstat": np.int16, "rstat": np.int16}
        tt = {k: np.asarray(t[k], dtype=dt)[order] for k, dt in arrays.items()}
        for k in ("fx", "fy", "fz", "res"):
            tt[k] = np.stack(t[k])[order]
        tt["frame_id"] = sorted(set(t["frame_id"]))
        out["tactile"][key] = tt
    for group in ("hand", "hand_cmd"):
        for side in ("left", "right"):
            bucket = out[group][side]
            if len(bucket["ts"]):
                order = np.argsort(bucket["ts"], kind="stable")
                bucket["ts"], bucket["val"] = bucket["ts"][order], bucket["val"][order]
    return out


# ---------------------------------------------------------------- 정렬 유틸
def split_arm(values: np.ndarray, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """arm_l_* / arm_r_* 접두사로 좌우 분리 (조인트 번호 순 정렬)."""
    def joint_no(name: str) -> int:
        digits = "".join(c for c in name if c.isdigit())
        return int(digits) if digits else 0

    out = {}
    for side, prefix in ARM_PREFIX.items():
        idx = sorted(
            (i for i, n in enumerate(names) if n.startswith(prefix)),
            key=lambda i: joint_no(names[i]),
        )
        if len(idx) != ARM_DOF:
            sys.exit(f"[CONV] {side} 팔 조인트가 {len(idx)}개 (기대 {ARM_DOF}): {names}")
        out[side] = values[:, idx]
    return out


def interp(grid: np.ndarray, ts: np.ndarray, values: np.ndarray) -> np.ndarray:
    """열별 선형보간. 격자가 소스 범위를 벗어나면 양 끝값으로 클램프(np.interp 기본)."""
    return np.stack([np.interp(grid, ts, values[:, j]) for j in range(values.shape[1])], axis=1)


def nearest_index(grid: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """격자 각 시점에 가장 가까운 소스 메시지 인덱스."""
    right = np.searchsorted(ts, grid)
    right = np.clip(right, 1, len(ts) - 1)
    left = right - 1
    pick_right = np.abs(ts[right] - grid) < np.abs(grid - ts[left])
    return np.where(pick_right, right, left)


def nominal_rate(master: np.ndarray) -> float:
    """카메라 공칭 rate. 드랍 간격(median 의 1.5배 초과)을 뺀 평균 간격의 역수.

    간격의 중앙값은 실제보다 높게 나오고, 전체 개수/구간 은 드랍만큼 낮게 나온다.
    """
    dt = np.diff(master)
    ok = dt < 1.5 * np.median(dt)
    return 1.0 / dt[ok].mean()


def fill_gaps(grid: np.ndarray, fps: int) -> tuple[np.ndarray, int]:
    """드랍으로 빠진 격자점을 채워 timeline 을 균일하게 유지.

    LeRobot 은 timestamp = index / fps 로 균일하다고 가정하므로 결손을 그대로 두면 이후 프레임
    라벨이 1/fps 씩 당겨짐. 채운 점은 이미지가 nearest 로 직전 프레임을 중복(그때 실제로 보이던
    마지막 이미지)하고 상태/액션은 정상 보간됨. 결손이 길어 --max-img-dt 를 넘으면 그 점은 제외됨.
    """
    period = 1.0 / fps
    out = [grid[0]]
    filled = 0
    for t in grid[1:]:
        k = int(round((t - out[-1]) / period))
        for _ in range(1, k):
            out.append(out[-1] + period)
            filled += 1
        out.append(t)
    return np.asarray(out), filled


def build_grid(data: dict, args, fps: int) -> tuple[np.ndarray, float]:
    """마스터 카메라 격자 → 각 소스 커버리지 안으로 클리핑 → 드랍 결손 채움."""
    grid = data["cam_ts"][MASTER_CAM]
    keep = np.ones(len(grid), dtype=bool)
    if not args.no_clip:
        streams = [data["arm_ts"], data["traj_ts"]] + [data["hand"][s]["ts"] for s in ("left", "right")]
        streams += [data["cam_ts"][k] for k in CAM_TOPIC if k != MASTER_CAM]
        streams += [t["ts"] for t in data.get("tactile", {}).values()]   # --tactile 일 때만 있음
        lo = max(s[0] for s in streams if len(s))
        hi = min(s[-1] for s in streams if len(s))
        keep = (grid >= lo) & (grid <= hi)
        if (~keep).any():
            log(f"  커버리지 밖 프레임 {int((~keep).sum())}개 제외 (전체 {len(grid)})")
    grid, filled = fill_gaps(grid[keep], fps)
    ratio = filled / len(grid) if len(grid) else 0.0
    if filled:
        log(f"  마스터 카메라 드랍 {filled}개 ({ratio * 100:.1f}%) 자리를 채움 — 이미지는 직전 프레임 중복")
    return grid, ratio


def select_images(grid: np.ndarray, data: dict, max_dt: float | None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """카메라별 nearest 인덱스. max_dt 를 넘는 프레임은 격자에서 제외."""
    keep = np.ones(len(grid), dtype=bool)
    sel: dict[str, np.ndarray] = {}
    for key in CAM_TOPIC:
        idx = nearest_index(grid, data["cam_ts"][key])
        dt = np.abs(data["cam_ts"][key][idx] - grid)
        log(f"  {key:17s} nearest 오차 median={np.median(dt) * 1e3:5.1f}ms max={dt.max() * 1e3:6.1f}ms")
        if max_dt is not None:
            keep &= dt <= max_dt
        sel[key] = idx
    if (~keep).any():
        log(f"  이미지 오차 > {max_dt * 1e3:.0f}ms 프레임 {int((~keep).sum())}개 제외")
        grid = grid[keep]
        sel = {k: v[keep] for k, v in sel.items()}
    return grid, sel


# ---------------------------------------------------------------- feature 정의
def make_features(cam_shape: dict[str, tuple], has_hand_cmd: bool, arm_vel: bool = False) -> dict:
    feats: dict[str, dict] = {}
    for key, shape in cam_shape.items():
        feats[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": tuple(shape),
            "names": ["height", "width", "channels"],
        }
    for side in ("left", "right"):
        feats[f"observation.state.{side}_arm"] = {
            "dtype": "float32",
            "shape": (ARM_DOF,),
            "names": [f"{ARM_PREFIX[side]}joint{i + 1}" for i in range(ARM_DOF)],
        }
        feats[f"action.{side}_arm"] = {
            "dtype": "float32",
            "shape": (ARM_DOF,),
            "names": [f"{ARM_PREFIX[side]}joint{i + 1}" for i in range(ARM_DOF)],
        }
        if arm_vel:
            for name in (f"observation.state.{side}_arm_vel", f"action.{side}_arm_vel"):
                feats[name] = {
                    "dtype": "float32",
                    "shape": (ARM_DOF,),
                    "names": [f"{ARM_PREFIX[side]}joint{i + 1}_vel" for i in range(ARM_DOF)],
                }
        feats[f"observation.state.{side}_hand"] = {
            "dtype": "float32",
            "shape": (HAND_DOF,),
            "names": [f"{side}_hand_motor{i + 1}_rad" for i in range(HAND_DOF)],
        }
        if has_hand_cmd:
            feats[f"action.{side}_hand"] = {
                "dtype": "float32",
                "shape": (HAND_DOF,),
                "names": [f"{side}_hand_motor{i + 1}_rad" for i in range(HAND_DOF)],
            }
    return feats


# ---------------------------------------------------------------- 에피소드 변환
def convert_episode(mcap_path: Path, dataset, plan: dict, args) -> int:
    """스캔 결과(plan)를 바탕으로 이미지를 2-pass 로 읽어 프레임을 채움."""
    data, grid = plan["data"], plan["grid"]
    n = len(grid)
    states, actions = plan["states"], plan["actions"]

    # 프레임별 이미지 메시지 인덱스 → 역인덱스(메시지 인덱스 → 프레임들)
    need: dict[str, dict[int, list[int]]] = {}
    for key, sel in plan["img_sel"].items():
        rev: dict[int, list[int]] = defaultdict(list)
        for frame_i, msg_i in enumerate(sel):
            rev[int(msg_i)].append(frame_i)
        need[key] = rev

    cam_rev = {v: k for k, v in CAM_TOPIC.items()}
    counters: dict[str, int] = defaultdict(lambda: -1)
    buffers: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    decode = Decoders()
    added = 0
    peak_buffered = 0

    def emit_ready() -> None:
        nonlocal added
        while added < n and len(buffers.get(added, {})) == len(CAM_TOPIC):
            frame = {f"observation.images.{k}": v for k, v in buffers.pop(added).items()}
            for name, arr in states.items():
                frame[name] = arr[added]
            for name, arr in actions.items():
                frame[name] = arr[added]
            frame["task"] = plan["task"]
            dataset.add_frame(frame)
            added += 1

    with mcap_path.open("rb") as fh:
        for schema, channel, message in make_reader(fh).iter_messages(topics=list(CAM_TOPIC.values())):
            key = cam_rev[channel.topic]
            counters[key] += 1
            frames = need[key].get(counters[key])
            if not frames:
                continue
            img = plan["pipe"](key, decode(channel, schema, message.data).data)
            for frame_i in frames:
                buffers[frame_i][key] = img
            peak_buffered = max(peak_buffered, len(buffers))
            emit_ready()

    emit_ready()
    if added != n:
        log(f"  경고: {n - added}개 프레임이 이미지 부족으로 누락됨")
    log(f"  프레임 {added}개 추가 (버퍼 최대 {peak_buffered}프레임)")
    dataset.save_episode()
    return added


def normalize_hand_units(states: dict, actions: dict, mode: str) -> str:
    """손 상태/명령을 rad 로 통일 (in-place). 반환: 판정된 원래 단위."""
    hand = [(d, k) for d in (states, actions) for k in d if k.endswith("_hand")]
    peak = max(float(np.abs(d[k]).max()) for d, k in hand)
    unit = mode if mode != "auto" else ("deg" if peak > RAD_LIMIT else "rad")
    if unit == "deg":
        for d, k in hand:
            d[k] = np.deg2rad(d[k]).astype(np.float32)
    log(f"  손 관절 단위: {unit} (|max| {peak:.2f})" + (" → rad 로 변환" if unit == "deg" else ""))
    return unit


def plan_episode(mcap_path: Path, args, pipe: ImagePipeline) -> dict:
    log(f"스캔: {mcap_path.name}")
    want_tactile, want_effort = bool(getattr(args, "tactile", False)), bool(getattr(args, "effort", False))
    data = scan(mcap_path, args.clock, pipe, tactile=want_tactile, effort=want_effort)
    tactile_missing = [f"{TACTILE_TOPIC[s]} sensor {i}" for s in ("left", "right") for i in TACTILE_SENSORS
                       if want_tactile and len(data["tactile"].get((s, i), {}).get("ts", [])) == 0]
    if tactile_missing:   # 클리핑 전에 판정: 촉각이 없으면 이 에피소드는 촉각 데이터셋에 넣을 수 없음
        log(f"  촉각 없음: {tactile_missing}")
        return {"tactile_missing": tactile_missing}
    master = data["cam_ts"].get(MASTER_CAM)
    if master is None or len(master) == 0:
        sys.exit(f"[CONV] 마스터 카메라 {CAM_TOPIC[MASTER_CAM]} 메시지 없음")
    if len(data["traj_ts"]) == 0:
        sys.exit(f"[CONV] 액션 토픽 {TRAJ_TOPIC} 메시지 없음")

    dt = np.diff(master)
    rate = nominal_rate(master)
    fps = args.fps or int(round(rate))
    log(
        f"  마스터(ego) {len(master)}개 / {master[-1] - master[0]:.1f}s "
        f"dt median={np.median(dt) * 1e3:.1f}ms p95={np.percentile(dt, 95) * 1e3:.1f}ms max={dt.max() * 1e3:.1f}ms "
        f"→ 공칭 {rate:.2f}Hz, fps={fps}"
    )
    if abs(rate - fps) / fps > 0.01:
        log(f"  주의: 공칭 {rate:.2f}Hz 를 fps={fps} 로 기록 → 에피소드 끝에서 "
            f"{abs(1 - rate / fps) * (master[-1] - master[0]):.2f}s 드리프트")

    grid, drop_ratio = build_grid(data, args, fps)
    if args.max_frames:
        grid = grid[: args.max_frames]
    grid, img_sel = select_images(grid, data, args.max_img_dt)
    if len(grid) == 0:
        sys.exit("[CONV] 정렬 가능한 프레임 없음")

    # 상태: 관측 스트림을 격자에 선형보간
    arm = split_arm(interp(grid, data["arm_ts"], data["arm_pos"]), data["arm_names"])
    states = {
        "observation.state.left_arm": arm["left"].astype(np.float32),
        "observation.state.right_arm": arm["right"].astype(np.float32),
    }
    for side in ("left", "right"):
        hand = data["hand"][side]
        if len(hand["ts"]) == 0:
            sys.exit(f"[CONV] {HAND_INFO_TOPIC[side]} 메시지 없음")
        if hand["val"].shape[1] != HAND_DOF:
            sys.exit(f"[CONV] {side} hand 모터 {hand['val'].shape[1]}개 (기대 {HAND_DOF})")
        states[f"observation.state.{side}_hand"] = interp(grid, hand["ts"], hand["val"]).astype(np.float32)

    # 액션: 100Hz 명령을 격자에 선형보간 (격자점에서 5ms 이내에 명령이 있어 ZOH 와 사실상 동일)
    traj = split_arm(interp(grid, data["traj_ts"], data["traj_pos"]), data["traj_names"])
    actions = {
        "action.left_arm": traj["left"].astype(np.float32),
        "action.right_arm": traj["right"].astype(np.float32),
    }
    has_hand_cmd = all(len(data["hand_cmd"][s]["ts"]) > 0 for s in ("left", "right"))
    if has_hand_cmd:
        for side in ("left", "right"):
            cmd = data["hand_cmd"][side]
            actions[f"action.{side}_hand"] = interp(grid, cmd["ts"], cmd["val"]).astype(np.float32)
    else:
        log(f"  경고: {HAND_CMD_TOPIC['left']} / {HAND_CMD_TOPIC['right']} 미녹화 → hand action 없음")
    normalize_hand_units(states, actions, getattr(args, "hand_unit", "auto"))

    extras: dict[str, np.ndarray] = {}
    tactile_qc: dict = {}
    if want_effort:
        eff = split_arm(interp(grid, data["arm_ts"], data["arm_eff"]), data["arm_names"])
        extras["observation.arm_effort"] = np.concatenate([eff["left"], eff["right"]], axis=1).astype(np.float32)
    if want_tactile:
        per_side = {s: [] for s in ("left", "right")}
        res, age = [], []
        for side in ("left", "right"):
            for sid, finger in TACTILE_SENSORS.items():
                t = data["tactile"][(side, sid)]
                i = np.searchsorted(t["ts"], grid, side="right") - 1   # as-of: stamp <= 격자 시각
                if (i < 0).any():
                    sys.exit(f"[CONV] {TACTILE_TOPIC[side]} sensor {sid}: 격자 앞에 샘플 없음 (클리핑 확인)")
                per_side[side].append(np.stack([t["fx"][i], t["fy"][i], t["fz"][i]], axis=-1).astype(np.int16))  # (n,127,3)
                rb = t["res"][i].astype(np.int16)
                fxy = np.where(rb[:, :2] > 127, rb[:, :2] - 256, rb[:, :2])          # Fx·Fy int8, Fz uint8
                res.append(np.concatenate([fxy, rb[:, 2:]], axis=1).astype(np.float32) * 0.1)   # N
                age.append(((grid - t["ts"][i]) * 1e3).astype(np.float32))
                ds = np.diff(t["seq"])
                rate = (len(t["ts"]) - 1) / max(t["ts"][-1] - t["ts"][0], 1e-9)
                tactile_qc[f"{side}_{finger}"] = {
                    "samples": int(len(t["ts"])), "rate_hz": round(float(rate), 2),
                    "seq_gaps": int((ds > 1).sum()), "seq_missing": int((ds[ds > 1] - 1).sum()),
                    "seq_dup_or_back": int((ds <= 0).sum()), "crc_false": int((~t["crc"]).sum()),
                    "age_ms_max": round(float(age[-1].max()), 1), "age_ms_p99": round(float(np.percentile(age[-1], 99)), 1),
                    "frame_id": t["frame_id"]}
        extras["observation.tactile.left"] = np.stack(per_side["left"], axis=1)    # (n, 2, 127, 3) int16
        extras["observation.tactile.right"] = np.stack(per_side["right"], axis=1)
        extras["observation.tactile_resultant"] = np.stack(res, axis=1)          # (n, 4, 3) N
        extras["observation.tactile_age_ms"] = np.stack(age, axis=1)             # (n, 4)
        worst = max(v["age_ms_max"] for v in tactile_qc.values())
        log("  촉각: " + ", ".join(f"{k} {v['rate_hz']}Hz gap{v['seq_gaps']} crc✗{v['crc_false']}" for k, v in tactile_qc.items())
            + f" | 최대 age {worst:.1f}ms")

    # 팔 속도 (--arm-vel): 위치와 같은 토픽, 같은 정렬
    arm_vel = bool(getattr(args, "arm_vel", False))
    if arm_vel:
        for label, topic, vel in (("관측", ARM_STATE_TOPIC, data["arm_vel"]), ("명령", TRAJ_TOPIC, data["traj_vel"])):
            missing = int(np.isnan(vel).any(axis=1).sum())
            if missing:
                sys.exit(f"[CONV] --arm-vel: {topic} 의 {label} 속도가 빈 메시지 {missing}/{len(vel)}개 — "
                         "이 에피소드는 --arm-vel 없이 변환")
        v = split_arm(interp(grid, data["arm_ts"], data["arm_vel"]), data["arm_names"])
        states["observation.state.left_arm_vel"] = v["left"].astype(np.float32)
        states["observation.state.right_arm_vel"] = v["right"].astype(np.float32)
        v = split_arm(interp(grid, data["traj_ts"], data["traj_vel"]), data["traj_names"])
        actions["action.left_arm_vel"] = v["left"].astype(np.float32)
        actions["action.right_arm_vel"] = v["right"].astype(np.float32)

    # task: --task 가 명시되면 우선, 아니면 bag 의 /task/instruction, 둘 다 없으면 기본값
    if args.task:
        task = args.task
    elif data["task"]:
        task = data["task"][-1]
        if len(data["task"]) > 1:
            log(f"  주의: {TASK_TOPIC} 에 지시문이 {len(data['task'])}개 — 마지막 것 사용: {task!r}")
        else:
            log(f"  task (bag): {task!r}")
    else:
        task = "deux demo"
        log(f"  주의: task 미지정 → {task!r}")

    return {
        "data": data,
        "grid": grid,
        "img_sel": img_sel,
        "states": states,
        "actions": actions,
        "fps": fps,
        "drop_ratio": drop_ratio,
        "has_hand_cmd": has_hand_cmd,
        "arm_vel": arm_vel,
        "cam_shape": {k: tuple(v) for k, v in data["cam_shape"].items()},
        "pipe": pipe,
        "task": task,
        "extras": extras,
        "tactile_qc": tactile_qc,
    }


def preview(mcap_path: Path, pipe: ImagePipeline, index: int, out_dir: Path) -> None:
    """카메라별 raw|보정 결과를 PNG 로 저장 — yaw/pitch/fov 를 눈으로 맞추기 위한 루프용."""
    out_dir.mkdir(parents=True, exist_ok=True)
    decode = Decoders()
    counters: dict[str, int] = defaultdict(lambda: -1)
    done: set[str] = set()
    cam_rev = {v: k for k, v in CAM_TOPIC.items()}
    with mcap_path.open("rb") as fh:
        for schema, channel, message in make_reader(fh).iter_messages(topics=list(CAM_TOPIC.values())):
            key = cam_rev[channel.topic]
            counters[key] += 1
            if counters[key] != index or key in done:
                continue
            data = decode(channel, schema, message.data).data
            raw = cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)
            proc = pipe(key, data)
            if pipe.swap_rb:
                proc = cv2.cvtColor(proc, cv2.COLOR_RGB2BGR)
            height = max(raw.shape[0], proc.shape[0])
            pair = [
                cv2.resize(im, (int(im.shape[1] * height / im.shape[0]), height))
                for im in (raw, proc)
            ]
            path = out_dir / f"preview_{key}.png"
            cv2.imwrite(str(path), np.hstack(pair))
            log(f"  {path}  raw{raw.shape[1]}x{raw.shape[0]} → {proc.shape[1]}x{proc.shape[0]}")
            done.add(key)
            if len(done) == len(CAM_TOPIC):
                break


def video_codec_kwargs(dataset_cls, vcodec: str) -> dict:
    """lerobot 0.5~0.6 은 create(vcodec=...), 0.7 부터는 create(rgb_encoder=RGBEncoderConfig(...))."""
    import inspect

    if "vcodec" in inspect.signature(dataset_cls.create).parameters:
        return {"vcodec": vcodec}
    from lerobot.configs.video import RGBEncoderConfig

    return {"rgb_encoder": RGBEncoderConfig(vcodec=vcodec)}


def main() -> None:
    ap = argparse.ArgumentParser(description="DEUX MCAP → LeRobot v3")
    ap.add_argument("input", type=Path, help="mcap 파일 또는 에피소드 디렉토리")
    ap.add_argument("-o", "--output", type=Path, default=None, help="LeRobot 데이터셋 root (--preview 시 불필요)")
    ap.add_argument("--repo-id", default="deux/deux_demo", help="LeRobot repo_id")
    ap.add_argument("--task", default=None,
                    help=f"언어 지시문. 미지정 시 bag 의 {TASK_TOPIC} 사용, 그것도 없으면 'deux demo'")
    ap.add_argument("--fps", type=int, default=None,
                    help="LeRobot fps 라벨 오버라이드 (격자는 항상 ego 카메라). 미지정 시 카메라 간격에서 추정")
    ap.add_argument("--clock", choices=["header", "log"], default="header",
                    help="정렬 기준 시각. header=캡처 시각(기본, stamp 없는 토픽은 log 폴백), log=레코더 수신시각")
    ap.add_argument("--max-img-dt", type=float, default=0.05, metavar="SEC",
                    help="어느 카메라든 nearest 이미지가 이보다 멀면 그 프레임 제외 (기본 0.05, 0=끔)")
    ap.add_argument("--max-drop", type=float, default=0.05, metavar="RATIO",
                    help="마스터 카메라 드랍 비율이 이보다 크면 에피소드 건너뜀 (기본 0.05, 0=끔)")
    ap.add_argument("--hand-unit", choices=["auto", "deg", "rad"], default="auto",
                    help="bag 의 손 관절 단위 (auto=값 범위로 판별). 출력은 항상 rad")
    ap.add_argument("--arm-vel", action="store_true",
                    help="팔 속도 feature 추가 (관측 joint_states.velocity, 명령 joint_trajectory velocities)")
    ap.add_argument("--no-clip", action="store_true", help="소스 커버리지 밖 프레임도 유지(끝값 클램프)")
    ap.add_argument("--no-swap-rb", action="store_true", help="JPEG 를 BGR→RGB 변환 없이 그대로 사용")
    ap.add_argument("--rotate", action="append", default=[], metavar="CAM=DEG",
                    help="카메라 회전 (예: --rotate left_hand_grasp=180). 90/180/270")
    ap.add_argument("--cams", type=Path, default=None, metavar="JSON",
                    help="카메라별 어안 보정 설정")
    ap.add_argument("--preview", type=int, nargs="?", const=500, default=None, metavar="IDX",
                    help="변환 대신 카메라별 raw|보정 비교 PNG 만 저장하고 종료 (기본 500번째 프레임)")
    ap.add_argument("--preview-dir", type=Path, default=Path("preview"), help="--preview 출력 디렉토리")
    ap.add_argument("--max-frames", type=int, default=None, help="에피소드당 프레임 수 제한(디버그)")
    ap.add_argument("--overwrite", action="store_true", help="출력 디렉토리가 있으면 삭제 후 생성")
    ap.add_argument("--vcodec", default="libsvtav1", help="비디오 코덱 (예: libx264)")
    args = ap.parse_args()
    if args.max_img_dt is not None and args.max_img_dt <= 0:
        args.max_img_dt = None

    rotate = parse_rotate(args.rotate)
    cams = load_cam_config(args.cams)
    mcaps = find_mcaps(args.input)
    log(f"에피소드 {len(mcaps)}개" + (f" / 회전 {rotate}" if rotate else ""))
    pipe = ImagePipeline(cams, rotate, swap_rb=not args.no_swap_rb)

    if args.preview is not None:
        preview(mcaps[0], pipe, args.preview, args.preview_dir)
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # 무거워서 지연 임포트

    if args.output is None:
        sys.exit("[CONV] -o/--output 필요")
    if args.output.exists():
        if not args.overwrite:
            sys.exit(f"[CONV] 출력 존재: {args.output} (--overwrite 로 덮어쓰기)")
        shutil.rmtree(args.output)

    dataset = None
    total = 0
    skipped: list[str] = []
    for mcap_path in mcaps:
        plan = plan_episode(mcap_path, args, pipe)
        if args.max_drop and plan["drop_ratio"] > args.max_drop:
            log(f"  건너뜀: 드랍 {plan['drop_ratio'] * 100:.1f}% > --max-drop {args.max_drop * 100:.0f}%")
            skipped.append(mcap_path.parent.name)
            continue
        if dataset is None:
            features = make_features(plan["cam_shape"], plan["has_hand_cmd"], plan["arm_vel"])
            log(f"fps={plan['fps']} / feature {len(features)}개")
            for name, spec in features.items():
                log(f"  {name:42s} {spec['dtype']:8s} {tuple(spec['shape'])}")
            dataset = LeRobotDataset.create(
                repo_id=args.repo_id,
                fps=plan["fps"],
                features=features,
                root=args.output,
                robot_type="deux",
                use_videos=True,
                **video_codec_kwargs(LeRobotDataset, args.vcodec),
            )
        elif plan["fps"] != dataset.fps:
            log(f"  경고: 이 에피소드 fps={plan['fps']} ≠ 데이터셋 fps={dataset.fps} — 라벨은 데이터셋 값으로 기록됨")
        total += convert_episode(mcap_path, dataset, plan, args)

    if dataset is None:
        sys.exit("[CONV] 변환된 에피소드 없음")
    dataset.finalize()
    log(f"완료: {args.output} (에피소드 {len(mcaps) - len(skipped)}, 프레임 {total})")
    if skipped:
        log(f"건너뛴 에피소드 {len(skipped)}개: {skipped}")


if __name__ == "__main__":
    main()
