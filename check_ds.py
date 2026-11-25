"""LeRobot v2.1 데이터셋 전체 점검 (구조 · 값 · 영상 프레임 수 · 변환 로그)."""
import json, re, subprocess, sys, collections
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
import argparse
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("dataset", type=Path)
ap.add_argument("--log", type=Path, default=None, help="변환 로그 (기본: <데이터셋>.log, 없으면 로그 점검 생략)")
args = ap.parse_args(); O = args.dataset; LOG = args.log or Path(str(O) + ".log"); FFPROBE = str(Path.home() / ".local/bin/ffprobe")
info = json.loads((O / "meta/info.json").read_text()); fps = info["fps"]
eps = [json.loads(l) for l in open(O / "meta/episodes.jsonl")]
cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
names = info["features"]["observation.state"]["names"]; a_names = info["features"]["action"]["names"]
# 열 위치는 이름으로 찾음 — 관절 버전(28/28)과 add_eef.py 버전(state +EEF, action EEF 또는 관절) 모두 점검
idx = lambda ns, *p: [k for k, nm in enumerate(ns) if nm.startswith(p)]
S_ARM, A_ARM = idx(names, "arm_l_", "arm_r_"), idx(a_names, "arm_l_", "arm_r_")
A_ARM_S = [names.index(a_names[k]) for k in A_ARM]                     # action 팔 관절에 대응하는 state 열
XYZ = lambda ns: [k for k, nm in enumerate(ns) if nm.endswith(("_eef_x", "_eef_y", "_eef_z"))]
S_XYZ, A_XYZ = XYZ(names), XYZ(a_names)
RJ3 = ("a", a_names.index("arm_r_joint3_rad")) if "arm_r_joint3_rad" in a_names else ("s", names.index("arm_r_joint3_rad"))
issues = collections.defaultdict(list); glob_idx = 0
per_ep = []
for e in eps:
    i, n = e["episode_index"], e["length"]; ch = i // info["chunks_size"]
    pf = O / f"data/chunk-{ch:03d}/episode_{i:06d}.parquet"
    if not pf.exists(): issues[i].append("parquet 없음"); continue
    t = pq.read_table(pf).to_pandas()
    if len(t) != n: issues[i].append(f"행 수 {len(t)} ≠ episodes.jsonl {n}")
    if not (t["frame_index"].values == np.arange(len(t))).all(): issues[i].append("frame_index 불연속")
    if not (t["episode_index"].values == i).all(): issues[i].append("episode_index 불일치")
    if not (t["index"].values == np.arange(glob_idx, glob_idx + len(t))).all(): issues[i].append("전역 index 불연속")
    glob_idx += len(t)
    ts = t["timestamp"].values.astype(float); dts = np.diff(ts)
    if np.abs(dts - 1 / fps).max() > 1e-3: issues[i].append(f"timestamp 간격 이상 (최대 {dts.max():.4f}s)")
    S = np.stack(t["observation.state"].values).astype(float); A = np.stack(t["action"].values).astype(float)
    if not (np.isfinite(S).all() and np.isfinite(A).all()): issues[i].append("NaN/inf")
    dA = np.abs(np.diff(A, axis=0)); dS = np.abs(np.diff(S, axis=0))
    jA = dA[:, A_ARM].max() if A_ARM else 0.0; jS = dS[:, S_ARM].max()   # 팔 한 프레임 최대 변화
    if jA > 0.25: issues[i].append(f"팔 action 점프 {jA:.2f} rad/frame ({a_names[A_ARM[int(np.argmax(dA[:, A_ARM].max(0)))]]})")
    if jS > 0.25: issues[i].append(f"팔 state 점프 {jS:.2f} rad/frame ({names[S_ARM[int(np.argmax(dS[:, S_ARM].max(0)))]]})")
    if A_XYZ:                                                          # EEF action: 한 프레임 5 cm 넘게 튐
        jE = dA[:, A_XYZ].max()
        if jE > 0.05: issues[i].append(f"EEF action 점프 {jE * 100:.1f} cm/frame")
    # 멈춘 신호: 오른팔·오른손 state 가 에피소드 내내 그대로 (센서 끊김)
    for grp, cols in (("오른팔", idx(names, "arm_r_")), ("오른손", idx(names, "right_hand")), ("왼팔", idx(names, "arm_l_"))):
        if np.ptp(S[:, cols], axis=0).max() < 1e-4: issues[i].append(f"{grp} state 가 에피소드 내내 고정 (센서 끊김?)")
    # 명령-상태 괴리 (팔): 1 초 이상 0.3 rad (EEF action 이면 위치 5 cm) 넘게 벌어짐
    if A_ARM: gap = np.abs(A[:, A_ARM] - S[:, A_ARM_S]).max(1); thr, unit = 0.3, "rad"
    else: gap = np.abs(A[:, A_XYZ] - S[:, S_XYZ]).max(1); thr, unit = 0.05, "m"
    run = 0; worst = 0
    for g in gap:
        run = run + 1 if g > thr else 0; worst = max(worst, run)
    if worst > fps: issues[i].append(f"팔 명령-상태 괴리 > {thr} {unit} 가 {worst / fps:.1f}s 지속")
    # 작업 수행 여부: 오른팔 j3 회전 (action 에 팔 관절이 없으면 state) · 오른손 쥠
    rj3 = np.ptp((A if RJ3[0] == "a" else S)[:, RJ3[1]]); rh = np.ptp(A[:, idx(a_names, "right_hand")], axis=0).max()
    if rj3 < 0.6: issues[i].append(f"오른팔 j3 회전 작음 ({rj3:.2f} rad) — 작업 미수행?")
    if rh < 0.2: issues[i].append(f"오른손 거의 안 움직임 ({rh:.2f} rad) — 집기 없음?")
    lh = np.ptp(A[:, idx(a_names, "left_hand")], axis=0).max()
    per_ep.append(dict(i=i, n=n, rj3=rj3, rh=rh, lh=lh, jA=jA, gapmax=gap.max()))
    for c in cams:
        vf = O / f"videos/chunk-{ch:03d}/{c}/episode_{i:06d}.mp4"
        if not vf.exists() or vf.stat().st_size < 1000: issues[i].append(f"영상 없음/비어 있음: {c}"); continue
        r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=codec_name,width,height,nb_read_packets", "-of", "csv=p=0", str(vf)], capture_output=True, text=True)
        try:
            codec, w, h, npk = r.stdout.strip().split(","); npk = int(npk)
        except Exception:
            issues[i].append(f"영상 읽기 실패: {c} {r.stderr[:80]}"); continue
        shp = info["features"][c]["shape"]
        if codec != "av1" or int(w) != shp[1] or int(h) != shp[0]: issues[i].append(f"{c} 형식 {codec} {w}x{h}")
        if npk != n: issues[i].append(f"{c} 영상 프레임 {npk} ≠ 데이터 {n}")
# ---- 변환 로그: 에피소드별 이미지 정렬 오차 · 드랍 채움 · 커버리지 제외
log = LOG.read_text(errors="ignore").splitlines() if LOG.exists() else []; cur = -1
logstats = collections.defaultdict(dict)
if not log: print(f"(변환 로그 {LOG} 없음 → 카메라 정렬 오차 점검 생략)")
for line in log:
    m = re.search(r"스캔: (\S+)", line)
    if m: cur += 1; logstats[cur]["file"] = m.group(1); continue
    m = re.search(r"(\w+)\s+nearest 오차 median=\s*([\d.]+)ms max=\s*([\d.]+)ms", line)
    if m and cur >= 0: logstats[cur][m.group(1)] = float(m.group(3))
    m = re.search(r"(드랍|채움|제외)[^\d]*(\d+)", line)
    if m and cur >= 0 and ("드랍" in line or "채움" in line): logstats[cur]["fill"] = logstats[cur].get("fill", 0) + int(m.group(2))
    if "커버리지 밖" in line and cur >= 0:
        m = re.search(r"(\d+)개 제외", line); logstats[cur]["clip"] = int(m.group(1)) if m else 0
for k, st in logstats.items():
    big = {c: v for c, v in st.items() if c not in ("file", "fill", "clip") and v > 40}
    if big: issues[k].append("카메라 정렬 오차 큼 " + ", ".join(f"{c} {v:.0f}ms" for c, v in big.items()))
    if st.get("fill", 0) > 15: issues[k].append(f"끊긴 프레임 채움 {st['fill']}개")
# ---- 요약
P = per_ep; L = np.array([p["n"] for p in P])
print(f"점검 에피소드 {len(eps)}개 · 카메라 {len(cams)}대 · 문제 표시 에피소드 {len(issues)}개")
print(f"길이: {L.min()}~{L.max()} 프레임 (중앙 {int(np.median(L))}), 2σ 밖 긴 에피소드: {[p['i'] for p in P if p['n'] > L.mean() + 2 * L.std()]}")
print(f"왼손이 0.05 rad 넘게 움직인 에피소드: {sum(p['lh'] > 0.05 for p in P)}개")
mx = {c: max((st.get(c, 0) for st in logstats.values()), default=0) for c in ["ego", "left_hand_grasp", "left_hand_side", "right_hand_grasp", "right_hand_side"]}
print("카메라별 정렬 오차 최대(ms):", {c: round(v) for c, v in mx.items()})
cnt = collections.Counter(re.sub(r"[\d.]+", "#", s) for v in issues.values() for s in v)
print("문제 유형별 개수:"); [print(f"  {n:3d} × {k}") for k, n in cnt.most_common()]
print("에피소드별 상세 (최대 40개):")
for i in sorted(issues)[:40]: print(f"  ep{i:03d} ({logstats.get(i, {}).get('file', '?')[:30]}): " + " | ".join(issues[i]))
