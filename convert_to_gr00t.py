#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pyarrow>=14",
# ]
# ///
"""LeRobot v2.1 데이터셋(convert_to_lerobot_v21.py 출력) → GR00T 학습용 데이터셋.

하는 일
  1. 데이터셋을 새 폴더로 복제 — 기본은 하드링크(추가 용량 거의 0). --copy 면 실제 복사
  2. meta/modality.json 생성 (state/action 28 = left_arm 0:7 · right_arm 7:14 · left_hand 14:21 ·
     right_hand 21:28, 카메라는 짧은 키, 언어는 task_index)
  3. 검증: 관절 이름 구간, 에피소드별 parquet 행 수, 카메라별 mp4 존재

하드링크라 두 폴더가 같은 파일을 가리키지만, 이 스크립트가 고치는 파일(modality.json, --task 로 바꾸는
tasks.jsonl / episodes.jsonl)은 새 파일로 써서 원본 LeRobot 데이터셋에는 영향 없음.
업로드·외부 복사 시에는 각자 완전한 데이터셋으로 취급됨.
stats.json / relative_stats.json 은 GR00T 가 학습 시작 시 자동 생성.

사용:
  uv run make_gr00t.py /datasets/.../LeRobot/deux_bread_barcode_scan_v21_20261023
      → 출력 기본값: 같은 상위 폴더의 ../gr00t/deux_bread_barcode_scan_gr00t_20261023
  uv run make_gr00t.py <v21 데이터셋> -o <출력> [--copy] [--task "Bread bag barcode scan"] [--overwrite]
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import sys
from pathlib import Path

GROUPS = [("left_arm", 0, 7, "arm_l_"), ("right_arm", 7, 14, "arm_r_"),
          ("left_hand", 14, 21, "left_hand"), ("right_hand", 21, 28, "right_hand")]
# add_eef.py 데이터셋용: 이름 접두사 → modality 그룹 (EEF 접두사를 먼저 봄)
NAME_GROUPS = [("left_eef", "left_eef_"), ("right_eef", "right_eef_"), ("left_arm", "arm_l_"),
               ("right_arm", "arm_r_"), ("left_hand", "left_hand"), ("right_hand", "right_hand")]
EEF_PREFIXES = ("left_eef_", "right_eef_")


def name_groups(names: list[str], what: str) -> list[tuple[str, int, int]]:
    """이름 목록을 그룹별 연속 구간 [(그룹, start, end)] 으로. 그룹이 흩어져 있거나 모르는 이름이면 종료."""
    out: list[tuple[str, int, int]] = []
    for k, n in enumerate(names):
        g = next((g for g, p in NAME_GROUPS if n.startswith(p)), None)
        if g is None:
            sys.exit(f"[GR00T] {what} 의 {k}번 이름 {n!r} 이 어느 그룹에도 안 맞음")
        if out and out[-1][0] == g:
            out[-1] = (g, out[-1][1], k + 1)
        elif any(o[0] == g for o in out):
            sys.exit(f"[GR00T] {what} 의 {g} 구간이 연속이 아님")
        else:
            out.append((g, k, k + 1))
    return out


def log(msg: str) -> None:
    print(f"[GR00T] {msg}", flush=True)


def default_output(src: Path) -> Path:
    """<root>/LeRobot/xxx_v21_yyy → <root>/gr00t/xxx_gr00t_yyy"""
    name = src.name.replace("_v21", "_gr00t") if "_v21" in src.name else f"{src.name}_gr00t"
    parent = src.parent.parent / "gr00t" if src.parent.name.lower() == "lerobot" else src.parent
    return parent / name


def clone(src: Path, dst: Path, copy: bool) -> str:
    """하드링크 복제. 다른 디스크이거나 하드링크를 지원하지 않는 파일시스템(exFAT 등)이면 자동으로 실제 복사."""
    if copy:
        shutil.copytree(src, dst)
        return "복사"
    copied = 0

    def link(s, d):
        nonlocal copied
        try:
            os.link(s, d)
        except OSError as e:
            if e.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            shutil.copy2(s, d)
            copied += 1

    shutil.copytree(src, dst, copy_function=link)
    return f"하드링크 불가 → 복사 {copied}개" if copied else "하드링크"


def write_new(path: Path, text: str) -> None:
    """새 inode 로 교체 — 하드링크된 원본 파일은 그대로 둠."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_modality(info: dict) -> dict:
    feats = info["features"]
    if info.get("codebase_version") != "v2.1":
        sys.exit(f"[GR00T] v2.1 데이터셋이 아님: codebase_version={info.get('codebase_version')}")
    names = feats["observation.state"]["names"]
    if any(n.startswith(EEF_PREFIXES) for n in names + feats["action"]["names"]):
        # add_eef.py 출력: 구간을 이름에서 찾음 (state 46 = 관절 28 + EEF 18, action 32 = EEF 18 + 손 14 등)
        return {
            "state": {g: {"original_key": "observation.state", "start": s, "end": e}
                      for g, s, e in name_groups(names, "observation.state")},
            "action": {g: {"original_key": "action", "start": s, "end": e}
                       for g, s, e in name_groups(feats["action"]["names"], "action")},
            "video": {k.split(".")[-1]: {"original_key": k} for k, v in feats.items() if v.get("dtype") == "video"},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }
    if len(names) != 28:
        sys.exit(f"[GR00T] observation.state 가 {len(names)}차원 (기대 28)")
    if feats["action"]["names"] != names:
        sys.exit("[GR00T] action 과 observation.state 의 관절 순서가 다름 (손 명령 미녹화 데이터셋?)")
    for g, s, e, prefix in GROUPS:
        if not all(n.startswith(prefix) for n in names[s:e]):
            sys.exit(f"[GR00T] {g} 구간 {s}:{e} 의 관절 이름이 {prefix}* 가 아님: {names[s:e]}")
    return {
        "state": {g: {"original_key": "observation.state", "start": s, "end": e} for g, s, e, _ in GROUPS},
        "action": {g: {"original_key": "action", "start": s, "end": e} for g, s, e, _ in GROUPS},
        "video": {k.split(".")[-1]: {"original_key": k} for k, v in feats.items() if v.get("dtype") == "video"},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def set_task(meta: Path, task: str) -> None:
    """모든 에피소드의 task 를 하나로 (task_index 0). parquet 은 이미 전부 0 일 때만."""
    tasks = [json.loads(l) for l in (meta / "tasks.jsonl").read_text().splitlines() if l.strip()]
    if len(tasks) != 1:
        sys.exit(f"[GR00T] --task 는 task 가 1개인 데이터셋만 지원 (현재 {len(tasks)}개)")
    write_new(meta / "tasks.jsonl", json.dumps({"task_index": 0, "task": task}, ensure_ascii=False) + "\n")
    eps = [json.loads(l) for l in (meta / "episodes.jsonl").read_text().splitlines() if l.strip()]
    for e in eps:
        e["tasks"] = [task]
    write_new(meta / "episodes.jsonl", "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eps))
    log(f"task → {task!r} ({tasks[0]['task']!r} 에서 변경)")


def verify(dst: Path, info: dict) -> None:
    import pyarrow.parquet as pq

    eps = [json.loads(l) for l in (dst / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    if len(eps) != info["total_episodes"]:
        sys.exit(f"[GR00T] episodes.jsonl {len(eps)}개 ≠ info.json {info['total_episodes']}개")
    cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    problems = []
    for e in eps:
        i = e["episode_index"]
        chunk = i // info["chunks_size"]
        pqf = dst / info["data_path"].format(episode_chunk=chunk, episode_index=i)
        if not pqf.exists():
            problems.append(f"ep{i} parquet 없음")
            continue
        if pq.read_metadata(pqf).num_rows != e["length"]:
            problems.append(f"ep{i} 행 수 {pq.read_metadata(pqf).num_rows} ≠ length {e['length']}")
        for c in cams:
            if not (dst / info["video_path"].format(episode_chunk=chunk, video_key=c, episode_index=i)).exists():
                problems.append(f"ep{i} {c} mp4 없음")
    if problems:
        sys.exit("[GR00T] 검증 실패:\n  " + "\n  ".join(problems[:20]))
    log(f"검증 OK — 에피소드 {len(eps)}개, 프레임 {info['total_frames']}, 카메라 {len(cams)}대")


def main() -> None:
    ap = argparse.ArgumentParser(description="LeRobot v2.1 → GR00T 학습용 데이터셋")
    ap.add_argument("src", type=Path, help="convert_to_lerobot_v21.py 로 만든 데이터셋 폴더")
    ap.add_argument("-o", "--output", type=Path, default=None, help="출력 폴더 (기본: ../gr00t/<이름 v21→gr00t>)")
    ap.add_argument("--copy", action="store_true", help="하드링크 대신 실제 복사")
    ap.add_argument("--task", default=None, help="GR00T 쪽 task 문자열 교체 (원본 LeRobot 은 그대로)")
    ap.add_argument("--overwrite", action="store_true", help="출력 폴더가 있으면 지우고 다시 만듦")
    a = ap.parse_args()

    src = a.src.expanduser().resolve()
    info = json.loads((src / "meta" / "info.json").read_text())
    modality = build_modality(info)  # 복제 전에 형식부터 확인
    dst = (a.output.expanduser() if a.output else default_output(src)).resolve()
    if dst == src:
        sys.exit("[GR00T] 출력이 원본과 같음 — -o 로 다른 경로 지정")
    if dst.exists():
        if not a.overwrite:
            sys.exit(f"[GR00T] 출력 존재: {dst} (--overwrite 로 덮어쓰기)")
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    how = clone(src, dst, a.copy)
    log(f"{how}: {src} → {dst}")
    write_new(dst / "meta" / "modality.json", json.dumps(modality, indent=2) + "\n")
    log(f"modality.json — state {list(modality['state'])}, action {list(modality['action'])}, "
        f"video {list(modality['video'])}")
    if a.task:
        set_task(dst / "meta", a.task)
    verify(dst, info)
    task = json.loads((dst / "meta" / "tasks.jsonl").read_text().splitlines()[0])["task"]
    log(f"완료: {dst} (task {task!r})")


if __name__ == "__main__":
    main()
