#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mcap>=1.1",
#     "mcap-ros2-support>=0.5",
#     "numpy>=1.24",
#     "opencv-python-headless>=4.8",
# ]
# ///
"""녹화된 MCAP 에피소드 검수 — LeRobot 변환 전에 쓸 수 있는 에피소드인지 판정.

에피소드마다 OK / WARN / FAIL 을 내고, FAIL 은 변환에서 빼야 하는 것.
토픽 이름은 convert_to_lerobot_v3.py 와 공유 (변환기가 읽는 토픽 = 검수하는 토픽).

FAIL (기본 기준, 옵션으로 조정)
  - 필수 토픽 누락 (카메라 5, 팔 상태/명령, 손 상태/명령)
  - 카메라 프레임 손실 > --max-drop (5%)
  - 1초 넘는 수신 공백 (블랙아웃)
  - 깨진 JPEG
  - RPi↔Thor 시계 어긋남 > --max-clock-ms (100ms) 또는 1970년 stamp (PTP 문제)
WARN
  - 카메라 손실 1% ~ --max-drop
  - 녹화 시작/끝에서 늦게 들어온 스트림 > 1초 (변환 시 그 구간이 잘림)
  - 손 관측값 이상치 (|rad| ≥ 3.1)
  - task 미기록 (/task/instruction 없음 → 변환 시 --task 로 지정)
참고만 (판정 무관): 녹화 시작 직후 수신 지연 — 늦게 왔을 뿐 손실 아님, header 기준 정렬이라 무관

사용:
  uv run audit_mcap.py /datasets/.../20261023                       # 날짜 폴더 = 에피소드 전부
  uv run audit_mcap.py <ep_dir> <ep_dir> --json audit.json --jobs 8
  uv run audit_mcap.py <날짜 폴더> --fast                            # JPEG 디코딩 생략 (마커만 확인)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_to_lerobot_v3 as core  # noqa: E402  토픽 정의 공유

cv2 = core.cv2

CAMS = {"ego": core.CAM_TOPIC["ego"],
        "L0": core.CAM_TOPIC["left_hand_grasp"], "L1": core.CAM_TOPIC["left_hand_side"],
        "R0": core.CAM_TOPIC["right_hand_grasp"], "R1": core.CAM_TOPIC["right_hand_side"]}
OTHERS = {"arm_state": core.ARM_STATE_TOPIC, "arm_cmd": core.TRAJ_TOPIC,
          "Linfo": core.HAND_INFO_TOPIC["left"], "Rinfo": core.HAND_INFO_TOPIC["right"],
          "Lcmd": core.HAND_CMD_TOPIC["left"], "Rcmd": core.HAND_CMD_TOPIC["right"]}
TOPICS = {**CAMS, **OTHERS}
RPI = ("L0", "L1", "R0", "R1", "Linfo", "Rinfo", "Lcmd", "Rcmd")  # 손 RPi 시계로 stamp 찍는 토픽
STAMP_MIN = 1.6e9  # 2020-09 이전 stamp 는 시계 미동기 (1970 등)
HAND_SENTINEL = 3.1


def episode_dirs(paths: list[Path]) -> list[Path]:
    """mcap 파일/에피소드 폴더/날짜 폴더 → 에피소드 폴더 목록."""
    out = []
    for p in paths:
        out += sorted({m.parent for m in core.find_mcaps(p)})
    return out


def audit(ep: Path, fast: bool) -> dict:
    mcaps = sorted(ep.glob("*.mcap"))
    dec = core.Decoders()
    rev = {v: k for k, v in TOPICS.items()}
    log = {k: [] for k in TOPICS}
    stamp = {k: [] for k in TOPICS}
    bad_jpeg = {k: 0 for k in CAMS}
    hand_max = {"Linfo": 0.0, "Rinfo": 0.0}
    tasks: set[str] = set()
    for f in mcaps:
        with f.open("rb") as fh:
            for schema, ch, msg in core.make_reader(fh).iter_messages(topics=[*TOPICS.values(), core.TASK_TOPIC]):
                m = dec(ch, schema, msg.data)
                if ch.topic == core.TASK_TOPIC:
                    if m.data:
                        tasks.add(m.data)
                    continue
                k = rev[ch.topic]
                log[k].append(msg.log_time / 1e9)
                h = getattr(m, "header", None)
                stamp[k].append(h.stamp.sec + h.stamp.nanosec / 1e9 if h is not None else 0.0)
                if k in CAMS:
                    b = bytes(m.data)
                    if fast:
                        ok = b.startswith(b"\xff\xd8") and b.rstrip(b"\x00").endswith(b"\xff\xd9")
                    else:
                        ok = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) is not None
                    bad_jpeg[k] += not ok
                elif k in hand_max and m.motors:
                    vals = [x.rad if hasattr(x, "rad") else np.deg2rad(x.degree) for x in m.motors]
                    hand_max[k] = max(hand_max[k], float(np.max(np.abs(vals))))

    firsts = [v[0] for v in log.values() if v]
    lasts = [v[-1] for v in log.values() if v]
    t0, t1 = (min(firsts), max(lasts)) if firsts else (0.0, 0.0)
    r = {"ep": ep.name, "path": str(ep), "dur": t1 - t0, "task": sorted(tasks), "topics": {}}
    ego_off = None
    for k in TOPICS:
        lg, sp = np.asarray(log[k]), np.asarray(stamp[k])
        t = {"n": int(len(lg))}
        if len(lg) >= 2:
            gaps = np.diff(lg)
            t.update(hz=len(lg) / max(lg[-1] - lg[0], 1e-9), gap_max=float(gaps.max()),
                     blackout_s=float(gaps[gaps > 1.0].sum()),
                     late_start=float(lg[0] - t0), early_end=float(t1 - lg[-1]))
            valid = sp > 0
            if valid.mean() > 0.9:  # stamp 를 채우는 토픽 (joint_trajectory 는 0)
                t["stamp_ok"] = bool(np.median(sp[valid]) > STAMP_MIN)
                t["off"] = float(np.median(lg[valid] - sp[valid]))
                if k in CAMS:  # 촬영 stamp 간격으로 실제 손실 계산
                    # 간격마다 "몇 프레임 분량인지" 반올림해서 빠진 장수를 셈 → 32~37ms 흔들림은 손실로 안 셈
                    g = np.diff(np.sort(sp[valid]))
                    period = float(np.median(g))
                    lost = int(np.clip(np.round(g / period) - 1, 0, None).sum()) if period > 0 else 0
                    t["drop"] = lost / (len(g) + 1 + lost)
                    t["bad_jpeg"] = bad_jpeg[k]
        if k in hand_max:
            t["abs_max"] = hand_max[k]
        r["topics"][k] = t
        if k == "ego":
            ego_off = t.get("off")
    # RPi 토픽의 시계 차 = (수신-stamp) 를 Thor 토픽(ego)과 비교. 네트워크 지연 수 ms 를 넘으면 시계 문제
    if ego_off is not None:
        for k in RPI:
            if "off" in r["topics"][k]:
                r["topics"][k]["clock_ms"] = (r["topics"][k]["off"] - ego_off) * 1e3
    return r


def judge(r: dict, a) -> tuple[str, list[str]]:
    fail, warn = [], []
    tp = r["topics"]
    missing = [k for k, t in tp.items() if t["n"] == 0]
    if missing:
        fail.append(f"토픽 없음 {missing}")
    if r["dur"] < 2.0:
        fail.append(f"너무 짧음 {r['dur']:.1f}s")
    for k in CAMS:
        d = tp[k].get("drop")
        if d is not None and d > a.max_drop:
            fail.append(f"{k} 손실 {d * 100:.0f}%")
        elif d is not None and d > 0.01:
            warn.append(f"{k} 손실 {d * 100:.1f}%")
        if tp[k].get("bad_jpeg"):
            fail.append(f"{k} 깨진 JPEG {tp[k]['bad_jpeg']}")
    black = {k: t["blackout_s"] for k, t in tp.items() if t.get("blackout_s", 0) > 0}
    if black:
        fail.append("공백>1s " + " ".join(f"{k}:{v:.1f}s" for k, v in black.items()))
    clock_bad = [k for k in RPI if tp[k].get("stamp_ok") is False
                 or abs(tp[k].get("clock_ms", 0)) > a.max_clock_ms]
    if clock_bad:
        worst = max((abs(tp[k].get("clock_ms", 0)) for k in clock_bad), default=0)
        fail.append(f"시계 어긋남 {clock_bad[:2]}{'…' if len(clock_bad) > 2 else ''} ({worst:.0f}ms 또는 1970 stamp)")
    trim = max((max(t.get("late_start", 0), t.get("early_end", 0)) for t in tp.values() if t["n"]), default=0)
    if trim > 1.0:
        warn.append(f"앞/뒤 {trim:.1f}s 잘림")
    for k in ("Linfo", "Rinfo"):
        if tp[k].get("abs_max", 0) >= HAND_SENTINEL:
            warn.append(f"{k} 이상치 {tp[k]['abs_max']:.2f}rad")
    if not r["task"]:
        warn.append("task 없음")
    elif len(r["task"]) > 1:
        warn.append(f"task {len(r['task'])}개")
    return ("FAIL" if fail else "WARN" if warn else "OK"), fail + warn


def main() -> None:
    ap = argparse.ArgumentParser(description="DEUX MCAP 에피소드 검수")
    ap.add_argument("inputs", type=Path, nargs="+", help="mcap 파일 / 에피소드 폴더 / 날짜 폴더")
    ap.add_argument("--json", type=Path, default=None, help="에피소드별 상세 결과 저장")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="병렬 프로세스 수")
    ap.add_argument("--fast", action="store_true", help="JPEG 전체 디코딩 대신 시작/끝 마커만 확인")
    ap.add_argument("--max-drop", type=float, default=0.05, help="카메라 손실 FAIL 기준 (기본 0.05)")
    ap.add_argument("--max-clock-ms", type=float, default=100.0, help="RPi↔Thor 시계 차 FAIL 기준 ms")
    a = ap.parse_args()

    eps = episode_dirs(a.inputs)
    print(f"[AUDIT] 에피소드 {len(eps)}개 검수 (jobs={a.jobs}{', fast' if a.fast else ''})", flush=True)
    with Pool(max(1, min(a.jobs, len(eps)))) as pool:
        results = pool.starmap(audit, [(ep, a.fast) for ep in eps])

    cams = list(CAMS)
    print(f"\n{'에피소드':30s} {'길이':>6s}  {'판정':4s}  손실%({' '.join(cams)})  {'최대공백':>7s}  사유")
    count = {"OK": 0, "WARN": 0, "FAIL": 0}
    for r in results:
        verdict, reasons = judge(r, a)
        r["verdict"], r["reasons"] = verdict, reasons
        count[verdict] += 1
        drops = " ".join(f"{r['topics'][k].get('drop', float('nan')) * 100:4.1f}" for k in cams)
        gmax = max((t.get("gap_max", 0) for t in r["topics"].values()), default=0) * 1e3
        print(f"{r['ep']:30s} {r['dur']:5.1f}s  {verdict:4s}  {drops}  {gmax:6.0f}ms  {'; '.join(reasons)}")

    tasks = sorted({t for r in results for t in r["task"]})
    print(f"\n[AUDIT] OK {count['OK']} / WARN {count['WARN']} / FAIL {count['FAIL']}  "
          f"(총 {sum(r['dur'] for r in results) / 60:.1f}분)  task: {tasks or '없음'}")
    fails = [r["ep"] for r in results if r["verdict"] == "FAIL"]
    if fails:
        print(f"[AUDIT] 변환에서 뺄 것 (FAIL): {' '.join(fails)}")
    if a.json:
        a.json.write_text(json.dumps(results, ensure_ascii=False, indent=1))
        print(f"[AUDIT] 상세: {a.json}")


if __name__ == "__main__":
    main()
