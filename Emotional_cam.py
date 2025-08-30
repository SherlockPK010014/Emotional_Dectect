import cv2
from deepface import DeepFace

CAM_INDEX = 0
FRAME_W, FRAME_H = 640, 480

ALPHA = 0.4          
MARGIN = 8.0         
ABS_THRESHOLD = 55.0 
SWITCH_N = 3         

WANTED = ["happy", "neutral", "surprise", "sad", "angry", "fear", "disgust"]

def analyze_safe(frame):
    """
    ลองใช้ retinaface ก่อน (แม่นกว่า) ถ้าไม่ได้ค่อยตกไป opencv
    รองรับ deepface เวอร์ชันที่ signature ต่างกัน
    """
    for backend in ("retinaface", "opencv"):
        try:
            return DeepFace.analyze(
                frame,
                actions=['emotion'],
                detector_backend=backend,
                enforce_detection=False,
                prog_bar=False
            )
        except TypeError:
            return DeepFace.analyze(frame, actions=['emotion'])
        except Exception:
            continue
  
    return DeepFace.analyze(frame, actions=['emotion'])

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    ema_scores = None
    last_dominant = None
    stable_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("ไม่พบสัญญาณกล้อง")
            break

        try:
            result = analyze_safe(frame)
            first = result[0] if isinstance(result, list) else result

            raw_scores = first.get('emotion') or first.get('emotions') or {}
            cur = {k: float(raw_scores.get(k, 0.0)) for k in WANTED}


            if ema_scores is None:
                ema_scores = cur.copy()
            else:
                for k in WANTED:
                    ema_scores[k] = ALPHA * cur[k] + (1 - ALPHA) * ema_scores[k]

            sorted_emos = sorted(ema_scores.items(), key=lambda x: -x[1])
            cur_dominant, cur_top = sorted_emos[0]
            second_best = sorted_emos[1][1] if len(sorted_emos) > 1 else 0.0

            force_switch = (cur_top - second_best) >= MARGIN or cur_top >= ABS_THRESHOLD

            if last_dominant is None:
                last_dominant = cur_dominant
                stable_count = 1
            else:
                if cur_dominant == last_dominant:
                    stable_count += 1
                elif force_switch:
                    last_dominant = cur_dominant
                    stable_count = 1
                else:
                    stable_count += 1
                    if stable_count >= SWITCH_N:
                        last_dominant = cur_dominant
                        stable_count = 1

            show_dom = last_dominant

            cv2.putText(frame, f"Emotion: {show_dom}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)

    
            y = 80
            for emo, val in sorted(ema_scores.items(), key=lambda x: -x[1]):
                cv2.putText(frame, f"{emo}: {val:.2f}%", (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
                y += 26

            region = first.get('region') or {}
            x, y0, w, h = (region.get('x'), region.get('y'), region.get('w'), region.get('h'))
            if all(isinstance(v, (int, float)) for v in [x, y0, w, h]):
                x, y0, w, h = int(x), int(y0), int(w), int(h)
                cv2.rectangle(frame, (x, y0), (x + w, y0 + h), (0, 200, 255), 2)

        except Exception as e:
            cv2.putText(frame, f"DeepFace error: {e}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

        cv2.imshow("Emotion Detector (press 'q' to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
