"""Measure how accurately the webcam can tell where you look.

Look at each dot as it appears; turn your head naturally. Twenty-five dots
calibrate, five more measure the error. Nothing is saved; the camera image
is only read for face landmarks. Space starts, Esc quits.
"""
import ctypes
import os
import random
import time
import tkinter as tk
import numpy as np
import gaze
from gaze import features

CAL = [(x, y) for y in (.018, .25, .5, .75, .982) for x in (.015, .25, .5, .75, .985)]
VAL = [(.2, .22), (.8, .22), (.5, .5), (.2, .8), (.8, .8)]
SETTLE, SAMPLE = 1.0, 1.0
SAVE = os.environ.get("GAZE_SAVE")  # optional .npz path for offline tuning  # seconds to move the eyes, then to record


random.shuffle(CAL)  # as TabunKoko does, so slouching is not learned as screen position


def fit(rows, targets):
    model = gaze.fit(rows, targets)
    return lambda f: gaze.predict(model, f)


def main():
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    import cv2
    import mp_loader
    mp = mp_loader.load()

    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.configure(bg="#161616", cursor="none")
    width, height = root.winfo_screenwidth(), root.winfo_screenheight()
    canvas = tk.Canvas(root, bg="#161616", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    state = {"go": False, "quit": False}
    root.bind("<space>", lambda e: state.update(go=True))
    root.bind("<Escape>", lambda e: state.update(quit=True))
    scale = root.winfo_fpixels("1i") / 96
    hdc = ctypes.windll.user32.GetDC(0)
    mm = ctypes.windll.gdi32.GetDeviceCaps(hdc, 4)  # HORZSIZE
    px_per_cm = width / (mm / 10) if mm else None

    def say(text):
        canvas.delete("all")
        canvas.create_text(width/2, height/2, text=text, fill="#f3f3f3", font=("Segoe UI", 16), justify="center")
        root.update()

    say("Gaze accuracy check\n\nLook at each blue dot until it moves. Turn your head naturally.\n\n"
        "Space or click: start      Esc: quit")
    import cameras
    from shortcuts import load_settings
    camera = (cameras.to_try(cameras.list_cameras(), load_settings()["cam_id"]) or [cameras.FIRST])[0]
    cap = cv2.VideoCapture(camera.dshow, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(3, 1280)   # same as TabunKoko, so the numbers match
    cap.set(4, 720)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    root.bind("<Button-1>", lambda e: state.update(go=True))
    root.lift()
    root.focus_force()
    waited = time.monotonic()
    while not state["go"] and not state["quit"]:
        if time.monotonic() - waited > 180:
            state["quit"] = True
        cap.read()
        root.update()
        time.sleep(.01)

    def look(points):
        rows, missed = [], 0
        for x, y in points:
            cx, cy = x * width, y * height
            got = []
            start = time.monotonic()
            while time.monotonic() - start < SETTLE + SAMPLE:
                if state["quit"]:
                    return None, missed
                t = time.monotonic() - start
                r = 12 * scale + max(0., SETTLE - t) * 40 * scale
                canvas.delete("all")
                canvas.create_oval(cx-r, cy-r, cx+r, cy+r, outline="#60cdff", width=2)
                canvas.create_oval(cx-6*scale, cy-6*scale, cx+6*scale, cy+6*scale, fill="#60cdff", outline="")
                root.update()
                ok, frame = cap.read()
                if not ok:
                    continue
                # Unmirrored RGB matching the app's UniGaze pipeline.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                found = mesh.process(rgb)
                if t >= SETTLE:
                    if found.multi_face_landmarks:
                        lm = found.multi_face_landmarks[0].landmark
                        got.append(features(lm, (rgb.shape[1], rgb.shape[0]), rgb=rgb, now=time.monotonic()))
                        if SAVE:
                            raw.append((len(raw_targets), np.array([[q.x, q.y, q.z] for q in lm], np.float32)))
                    else:
                        missed += 1
            rows.append(np.array(got))
            raw_targets.append((cx, cy))
        return rows, missed

    raw, raw_targets = [], []
    cal, miss_a = look(CAL)
    val, miss_b = (None, 0) if cal is None else look(VAL)
    cap.release()
    if SAVE and raw:
        # Numbers only: face landmark coordinates per frame and the dot looked at.
        np.savez_compressed(SAVE, dot=np.array([d for d, _ in raw]), landmarks=np.stack([l for _, l in raw]),
                            targets=np.array(raw_targets), calibration_dots=len(CAL), screen=(width, height))
    if cal is None or val is None:
        root.destroy()
        print("Stopped before the end.")
        return
    if any(len(r) == 0 for r in cal + val):
        root.destroy()
        print("Face not found at some dots. Check lighting and that your face is in view.")
        return

    target = lambda pts, rows: np.vstack([np.tile([x*width, y*height], (len(r), 1)) for (x, y), r in zip(pts, rows)])
    predict = fit(np.vstack(cal), target(CAL, cal))
    errors, jitter, signed = [], [], []
    canvas.delete("all")
    for (x, y), rows in zip(VAL, val):
        guess = predict(rows)
        mean = guess.mean(0)
        errors.append(np.hypot(*(mean - [x*width, y*height])))
        signed.append(mean - [x*width, y*height])
        jitter.append(np.hypot(*guess.std(0)))
        canvas.create_oval(x*width-8, y*height-8, x*width+8, y*height+8, fill="#60cdff", outline="")
        canvas.create_line(x*width, y*height, *mean, fill="#a6a6a6")
        canvas.create_oval(mean[0]-8, mean[1]-8, mean[0]+8, mean[1]+8, outline="#fce100", width=2)
    cm = lambda px: f" ({px / px_per_cm:.1f} cm)" if px_per_cm else ""
    summary = (f"screen {width}x{height}, frames without a face: {miss_a + miss_b}\n"
               f"average error: {np.mean(errors):.0f} px{cm(np.mean(errors))}, "
               f"worst: {np.max(errors):.0f} px{cm(np.max(errors))}\n"
               f"average offset: x {np.mean(signed, 0)[0]:+.0f} px (minus is left), y {np.mean(signed, 0)[1]:+.0f} px\n"
               f"jitter frame to frame: {np.mean(jitter):.0f} px{cm(np.mean(jitter))}")
    canvas.create_text(width/2, height-90*scale, text=summary + "\n\nblue: where you looked   yellow: estimate   (any key closes)",
                       fill="#f3f3f3", font=("Segoe UI", 13), justify="center")
    root.bind("<Key>", lambda e: state.update(quit=True))
    state["quit"] = False
    start = time.monotonic()
    while not state["quit"] and time.monotonic() - start < 15:
        root.update()
        time.sleep(.03)
    root.destroy()
    print(summary)
    print("per point error px:", [round(e) for e in errors])


if __name__ == "__main__":
    main()
