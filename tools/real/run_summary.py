#!/usr/bin/env python3
"""tools/real/run_summary.py - 실물 주차 한 회차 로그 -> 결과 표 한 줄 + 회차 정보 (run_case.sh 가 부름)

역할: launch 로그 (tee 로 남긴 <CASE>_<RUN>.log) 에서 결과·시간·기어·odom 끝 오차·선 침범을 뽑고, 손 측정 6 개
      (F R Lf Lr Cf Cr, mm, 은색 나사 검은 판 가장자리 -> 선 안쪽 끝) 를 받아 끝 위치 오차를 계산해
      - 결과 표 (real_parallel.csv 와 같은 열) 에 한 줄 추가 (없으면 머리줄부터)
      - bag 폴더에 meta.json (회차 정보: 케이스, 회차, launch 인자, 커밋, 출발, 결과, 손 측정, 칸 확정 위치) 저장
계산: end_x = (R - F) / 2 (+ = 칸 중심보다 앞), end_y = ((Cf + Cr) - (Lf + Lr)) / 4, yaw = atan((Lr - Lf) / 118) deg
      search_s = CRUISE -> 탐색 DONE/FAIL, total_s = CRUISE -> 주차 DONE/FAIL, plan_s = "plan ok in" 값
실행: python3 tools/real/run_summary.py LOG --case AC_B_r --run 1 --bag ~/bags/<이름> --csv ~/bags/real_runs.csv \
          [--start side110_back485] [--args "pick:=1 entry_gear:=-1"] [--commit abc1234] \
          [--measure 50 70 18 19 20 21] [--ask]
      --ask 면 출발·손 측정을 화면에서 물음 (Enter = 비움)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse                                                                     # 인자
import csv                                                                          # 결과 표
import datetime                                                                     # 날짜
import json                                                                         # 회차 정보
import math                                                                         # 각도
import os                                                                           # 경로
import re                                                                           # 로그 읽기

HEADER = ("date,method,commit,case,run,start_mark,result,fail_reason,search_s,plan_s,total_s,gears,F_mm,R_mm,Lf_mm,"
          "Lr_mm,Cf_mm,Cr_mm,end_x_mm,end_y_mm,end_yaw_deg,intr_mm,side_over_mm,contact,hand_stop,bag,note").split(",")
MEASURE = ("F", "R", "Lf", "Lr", "Cf", "Cr")                                        # 손 측정 순서
WHEEL_BASE_MM = 118.0                                                               # Lf, Lr 사이 거리 (yaw 계산)
STAMP = r"\[(\d+\.\d+)\]"                                                           # 로그 시각


def times(text, what):
    """Return the stamps in seconds of the log lines that contain the text what."""
    return [float(m.group(1)) for m in re.finditer(STAMP + r"[^\n]*?" + re.escape(what), text)]


def first(text, pattern, cast=float):
    """Return the first group of pattern in text, cast, or None."""
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def parse_log(text):
    """Return the run summary (dict) read from a slot_parallel_real launch log."""
    cruise = times(text, "slot search CRUISE")
    t0 = cruise[0] if cruise else None
    s_end = (times(text, "slot search DONE") + times(text, "slot search FAIL"))
    p_end = (times(text, "slot parallel DONE") + times(text, "slot parallel FAIL"))
    if times(text, "slot parallel DONE"):
        result = "DONE"
    elif p_end or times(text, "slot search FAIL"):
        result = "FAIL"
    elif times(text, "slot search DONE"):
        result = "SEARCH_DONE"                                                      # search_only 또는 주차 중 끊김
    else:
        result = "ABORT"                                                            # 탐색 중 끊김 (Ctrl+C 등)
    reason = ""
    if result == "FAIL":
        reason = ("row_end" if "row end:" in text else "max_dist" if "max_dist" in text and "no slot" in text
                  else "plan" if times(text, "slot parallel FAIL") else "search")
    end = re.search(r"DRIVE end \(odom\): x ([-+\d.]+) y ([-+\d.]+) mm, yaw ([-+\d.]+) deg, line intrusion ([\d.]+) mm",
                    text)
    slot = re.search(r"from start \(([-\d.]+), ([-\d.]+)\), length ([\d.]+), width ([\d.]+)", text)
    return {
        "result": result, "fail_reason": reason,
        "search_s": round(min(s_end) - t0, 1) if t0 is not None and s_end else None,
        "plan_s": first(text, r"plan ok in ([\d.]+) s"),
        "total_s": round(min(p_end or s_end) - t0, 1) if t0 is not None and (p_end or s_end) else None,
        "gears": first(text, r"plan ok in [\d.]+ s[^\n]*?gears (\d+)", int),
        "odom_end": [float(v) for v in end.groups()[:3]] if end else None,                 # x mm, y mm, yaw deg
        "intr_mm": float(end.group(4)) if end else None,
        "slot": [float(v) for v in slot.groups()] if slot else None,                         # 출발 기준 x, y, 길이, 폭
    }


def end_pose(m):
    """Return (end_x mm, end_y mm, yaw deg) from hand measurements {F, R, Lf, Lr, Cf, Cr}, or Nones if incomplete."""
    if any(m.get(k) is None for k in MEASURE):
        return None, None, None
    return (round((m["R"] - m["F"]) / 2, 1), round(((m["Cf"] + m["Cr"]) - (m["Lf"] + m["Lr"])) / 4, 1),
            round(math.degrees(math.atan((m["Lr"] - m["Lf"]) / WHEEL_BASE_MM)), 2))


def csv_row(info, case, run, start, commit, bag, m, when, note=""):
    """Return the result table row (dict over HEADER)."""
    ex, ey, eyaw = end_pose(m)
    odom = info["odom_end"]
    auto = [f"칸 확정 x {info['slot'][0]:.3f} y {info['slot'][1]:.3f} (출발 기준)" if info["slot"] else "",
            f"odom 끝 x {odom[0]:+.1f} mm yaw {odom[2]:+.2f} deg" if odom else "", note]
    row = dict.fromkeys(HEADER, "")
    row.update(date=when, method="rule_based", commit=commit, case=case, run=run, start_mark=start,
               result=info["result"], fail_reason=info["fail_reason"], search_s=info["search_s"],
               plan_s=info["plan_s"], total_s=info["total_s"], gears=info["gears"],
               end_x_mm=ex, end_y_mm=ey, end_yaw_deg=eyaw, intr_mm=info["intr_mm"], bag=bag,
               note=". ".join(s for s in auto if s))
    row.update({f"{k}_mm": m.get(k) for k in MEASURE})
    return {k: ("" if v is None else v) for k, v in row.items()}


def append_csv(path, row):
    """Append row to the csv at path (writing the header first if the file is new)."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerow(row)


def ask(prompt):
    """Return the number typed for prompt, or None on Enter (asks again on a typo)."""
    while True:
        s = input(prompt).strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            print("  숫자만 (Enter = 비움)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log")
    ap.add_argument("--case", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bag", default="")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--start", default="")
    ap.add_argument("--args", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--hand", default="no", help="손으로 멈춤 yes / no")
    ap.add_argument("--measure", nargs=6, type=float, metavar=MEASURE)
    ap.add_argument("--ask", action="store_true")
    a = ap.parse_args(argv)
    with open(a.log, encoding="utf-8", errors="replace") as f:
        info = parse_log(f.read())
    print(f"결과 {info['result']} {info['fail_reason']} | 탐색 {info['search_s']} s, 계획 {info['plan_s']} s, "
          f"전체 {info['total_s']} s, 기어 {info['gears']} | odom 끝 {info['odom_end']} | 침범 {info['intr_mm']} mm")
    m = dict(zip(MEASURE, a.measure)) if a.measure else {}
    if a.ask and not a.measure and info["result"] == "DONE":
        print("손 측정 (mm, 은색 나사 검은 판 가장자리 -> 선 안쪽 끝, Enter = 비움):")
        m = {k: ask(f"  {k}: ") for k in MEASURE}
    m = {k: (int(v) if v is not None and float(v).is_integer() else v) for k, v in m.items()}
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    row = csv_row(info, a.case, a.run, a.start, a.commit, a.bag, m, when, a.note)
    row["hand_stop"] = a.hand
    append_csv(a.csv, row)
    print(f"표에 추가: {a.csv}")
    print("  " + ",".join(str(row[k]) for k in HEADER))
    if a.bag and os.path.isdir(a.bag):
        meta = {"case": a.case, "run": a.run, "date": when, "launch_args": a.args, "commit": a.commit,
                "hand_stop": a.hand,
                "start_mark": a.start, "log": os.path.abspath(a.log), "measure_mm": m,
                "end": dict(zip(("x_mm", "y_mm", "yaw_deg"), end_pose(m))), **info}
        with open(os.path.join(a.bag, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"회차 정보: {os.path.join(a.bag, 'meta.json')}")


if __name__ == "__main__":
    main()
