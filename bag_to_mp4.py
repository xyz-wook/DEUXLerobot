#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mcap>=1.1",
#     "mcap-ros2-support>=0.5",
# ]
# ///
"""MCAP 에피소드의 카메라 토픽만 mp4 로 뽑는 리뷰용 도구.

JPEG 페이로드를 ffmpeg 에 그대로 흘려 H.264 로 재인코딩. cv2 불필요 (mcap + ffmpeg 만).
프레임 드랍 자리는 직전 프레임을 반복해 실제 시간축 유지 → 리뷰에서 "멈춤" 으로 보이는 게 정직한 표현.
카메라마다 mp4 하나. --grid 면 다섯 대를 한 화면에 합친 mp4 도 추가.

의존: mcap, mcap-ros2-support, ffmpeg (PATH)
사용:
  python3 bag_to_mp4.py ~/DeuxDataset/20260922/deux001_ep0001_003431592
  python3 bag_to_mp4.py ~/DeuxDataset/20260922 --topics ego --crf 28      # 디렉토리 = 에피소드 전부
  python3 bag_to_mp4.py <episode> --grid --max-seconds 30                  # 앞 30초만, 합본 포함
"""
from __future__ import annotations

import argparse
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

try:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
except Exception as exc:  # noqa: BLE001
    sys.exit(f"[MP4] 의존성 누락 ({exc}) — pip install mcap mcap-ros2-support")

CAM_TOPIC = {
    "ego": "/camera/image_transformed/compressed",
    "left_hand_grasp": "/hand/left/cam0/compressed",
    "left_hand_side": "/hand/left/cam1/compressed",
    "right_hand_grasp": "/hand/right/cam0/compressed",
    "right_hand_side": "/hand/right/cam1/compressed",
}
# --grid 배치 (3열 × 2행). 가운데 위 = ego, 양옆 = 손 cam0(grasp), 아래 양옆 = cam1(side)
GRID = [["left_hand_grasp", "ego", "right_hand_grasp"],
        ["left_hand_side", None, "right_hand_side"]]


def log(msg: str) -> None:
    print(f"[MP4] {msg}", flush=True)


def find_mcaps(path: Path) -> list[Path]:
    if path.is_file() and path.suffix == ".mcap":
        return [path]
    if path.is_dir():
        found = sorted(path.rglob("*.mcap"))
        if found:
            return found
    sys.exit(f"[MP4] mcap 없음: {path}")


def stamp_of(msg, decoded, clock: str) -> float:
    if clock == "header":
        h = decoded.header.stamp
        if h.sec or h.nanosec:
            return h.sec + h.nanosec / 1e9
    return msg.log_time / 1e9


def read_frames(mcap_path: Path, topics: dict[str, str], clock: str, max_s: float | None) -> dict[str, list]:
    """토픽별 [(stamp, jpeg_bytes), ...]. JPEG 는 디코딩하지 않고 바이트 그대로."""
    factory = DecoderFactory()
    decoders: dict[int, object] = {}
    rev = {v: k for k, v in topics.items()}
    frames: dict[str, list] = {k: [] for k in topics}
    t0: float | None = None
    with mcap_path.open("rb") as fh:
        for schema, channel, message in make_reader(fh).iter_messages(topics=list(topics.values())):
            dec = decoders.get(schema.id)
            if dec is None:
                dec = decoders[schema.id] = factory.decoder_for(channel.message_encoding, schema)
            m = dec(message.data)
            t = stamp_of(message, m, clock)
            if t0 is None:
                t0 = message.log_time / 1e9
            if max_s is not None and message.log_time / 1e9 - t0 > max_s:
                break
            frames[rev[channel.topic]].append((t, bytes(m.data)))
    for k in frames:
        frames[k].sort(key=lambda x: x[0])
    return frames


def nominal_fps(stamps: list[float]) -> float:
    """드랍 간격(median 의 1.5배 초과)을 뺀 평균 간격의 역수."""
    dt = [b - a for a, b in zip(stamps, stamps[1:])]
    if not dt:
        return 30.0
    med = st.median(dt)
    ok = [d for d in dt if d < 1.5 * med] or dt
    return 1.0 / (sum(ok) / len(ok))


def encode(frames: list, fps: int, out: Path, crf: int, fill: bool, label: str) -> tuple[int, int]:
    """JPEG 시퀀스 → mp4. 반환 (기록 프레임 수, 채운 프레임 수)."""
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(fps), "-i", "pipe:0",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    period = 1.0 / fps
    written = filled = 0
    prev_t = None
    try:
        for t, jpg in frames:
            if fill and prev_t is not None:
                k = int(round((t - prev_t) / period))
                for _ in range(1, k):            # 드랍 자리 = 직전 프레임 반복
                    proc.stdin.write(prev_jpg)
                    filled += 1
            proc.stdin.write(jpg)
            written += 1
            prev_t, prev_jpg = t, jpg
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        sys.exit(f"[MP4] ffmpeg 실패 ({label}, rc={rc})")
    return written, filled


def encode_grid(paths: dict[str, Path], out: Path, crf: int, fps: int) -> None:
    """개별 mp4 다섯 개를 3×2 로 합침 (ego 는 가운데 위, 손은 손 카메라 해상도로 축소)."""
    inputs, filt = [], []
    cell_w, cell_h = 640, 480
    idx = {}
    for r, row in enumerate(GRID):
        for c, key in enumerate(row):
            if key is None or key not in paths:
                continue
            idx[key] = len(idx)                  # ffmpeg 입력 번호 (inputs 는 "-i" 포함 2토큰이라 len 사용 불가)
            inputs += ["-i", str(paths[key])]
            filt.append(f"[{idx[key]}:v]scale={cell_w}:{cell_h}:force_original_aspect_ratio=decrease,"
                        f"pad={cell_w}:{cell_h}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{idx[key]}]")
    layout, refs = [], []
    for r, row in enumerate(GRID):
        for c, key in enumerate(row):
            if key is None or key not in idx:
                continue
            layout.append(f"{c * cell_w}_{r * cell_h}")
            refs.append(f"[v{idx[key]}]")
    filt.append(f"{''.join(refs)}xstack=inputs={len(refs)}:layout={'|'.join(layout)}:fill=black[out]")
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filt), "-map", "[out]",
           "-r", str(fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    if subprocess.run(cmd).returncode != 0:
        sys.exit("[MP4] grid 합성 실패")


def main() -> None:
    ap = argparse.ArgumentParser(description="MCAP 카메라 토픽 → mp4")
    ap.add_argument("input", type=Path, help="mcap 파일 또는 에피소드/날짜 디렉토리")
    ap.add_argument("-o", "--out-dir", type=Path, default=None,
                    help="출력 디렉토리 (기본: 각 에피소드 폴더 안 mp4/)")
    ap.add_argument("--topics", nargs="+", default=list(CAM_TOPIC), choices=list(CAM_TOPIC),
                    metavar="CAM", help=f"뽑을 카메라 (기본 전부): {list(CAM_TOPIC)}")
    ap.add_argument("--fps", type=int, default=None, help="출력 fps (기본: 카메라 간격에서 추정)")
    ap.add_argument("--crf", type=int, default=23, help="H.264 품질 (낮을수록 좋음, 기본 23)")
    ap.add_argument("--clock", choices=["header", "log"], default="header",
                    help="프레임 시각 기준 (기본 header=캡처 시각)")
    ap.add_argument("--no-fill", action="store_true", help="드랍 자리를 채우지 않음 (시간축이 줄어듦)")
    ap.add_argument("--grid", action="store_true", help="다섯 카메라를 한 화면에 합친 mp4 도 생성")
    ap.add_argument("--max-seconds", type=float, default=None, help="앞부분 N초만 (미리보기용)")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("[MP4] ffmpeg 가 PATH 에 없음 — sudo apt install ffmpeg")
    topics = {k: CAM_TOPIC[k] for k in args.topics}

    for mcap_path in find_mcaps(args.input):
        ep = mcap_path.parent
        out_dir = args.out_dir or (ep / "mp4")
        out_dir.mkdir(parents=True, exist_ok=True)
        log(f"{ep.name}")
        frames = read_frames(mcap_path, topics, args.clock, args.max_seconds)
        made: dict[str, Path] = {}
        fps_used = args.fps
        for key, seq in frames.items():
            if not seq:
                log(f"  {key:17s} 메시지 없음 — 건너뜀")
                continue
            stamps = [t for t, _ in seq]
            rate = nominal_fps(stamps)
            fps = args.fps or int(round(rate))
            fps_used = fps_used or fps
            out = out_dir / f"{ep.name}_{key}.mp4"
            written, filled = encode(seq, fps, out, args.crf, not args.no_fill, key)
            span = stamps[-1] - stamps[0]
            drop = filled / (written + filled) * 100 if written + filled else 0.0
            log(f"  {key:17s} {written:5d}프레임 {span:6.1f}s  실측 {written / span if span else 0:4.1f}fps  "
                f"→ {fps}fps 로 기록, 드랍 채움 {filled}개 ({drop:.1f}%)  {out.stat().st_size / 1e6:6.1f}MB")
            made[key] = out
        if args.grid and len(made) >= 2:
            out = out_dir / f"{ep.name}_grid.mp4"
            encode_grid(made, out, args.crf, fps_used or 30)
            log(f"  {'grid':17s} → {out.name}  {out.stat().st_size / 1e6:6.1f}MB")


if __name__ == "__main__":
    main()
