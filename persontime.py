import time
import csv
from collections import OrderedDict
import numpy as np
import cv2
import torch
import pandas as pd
from datetime import datetime

# -------------------
# Centroid Tracker
# -------------------
class CentroidTracker:
    def __init__(self, max_disappeared=40, max_distance=80):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, bbox):
        self.objects[self.next_object_id] = bbox
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for bbox in rects:
                self.register(bbox)
        else:
            object_ids = list(self.objects.keys())
            object_bboxes = list(self.objects.values())
            object_centroids = np.zeros((len(object_bboxes), 2), dtype="int")
            for (i, (sX, sY, eX, eY)) in enumerate(object_bboxes):
                object_centroids[i] = (int((sX + eX) / 2.0), int((sY + eY) / 2.0))

            D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = rects[col]
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            unused_cols = set(range(0, D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(rects[col])

        return self.objects

# -------------------
# Main Class
# -------------------
class PersonCounterTracker:
    def __init__(self, source=0, save_csv="people_log.csv", model_name='yolov5s', conf_thres=0.4):
        self.source = source
        self.save_csv = save_csv
        self.model_name = model_name
        self.conf_thres = conf_thres

        print("Loading YOLOv5 model (first time may take a while)...")
        self.model = torch.hub.load('ultralytics/yolov5', model_name, pretrained=True)
        self.model.conf = conf_thres
        self.person_class_index = 0

        self.tracker = CentroidTracker(max_disappeared=40, max_distance=90)
        self.metadata = {}

    def _bbox_from_xywh(self, x, y, w, h):
        return (int(x - w/2), int(y - h/2), int(x + w/2), int(y + h/2))

    def run(self):
        cap = cv2.VideoCapture(self.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.model(img, size=640)
            detections = results.xywh[0].cpu().numpy()

            rects = []
            for det in detections:
                x_c, y_c, w, h, conf, cls = det
                cls = int(cls)
                if cls == self.person_class_index and conf >= self.conf_thres:
                    rects.append(self._bbox_from_xywh(x_c, y_c, w, h))

            objects = self.tracker.update(rects)
            now_ts = time.time()

            for object_id, bbox in objects.items():
                if object_id not in self.metadata:
                    self.metadata[object_id] = {
                        "first_seen": now_ts,
                        "last_seen": now_ts,
                        "total_seconds": 0.0,
                        "present": True,
                        "last_timestamp": now_ts
                    }
                else:
                    meta = self.metadata[object_id]
                    if meta["present"]:
                        dt = now_ts - meta["last_timestamp"]
                        meta["total_seconds"] += dt
                    meta["last_seen"] = now_ts
                    meta["last_timestamp"] = now_ts

            present_ids = set(objects.keys())
            for object_id, meta in self.metadata.items():
                if object_id not in present_ids:
                    if meta.get("present", False):
                        meta["present"] = False

            # ------------- แสดงผล -------------
            current_time = datetime.now().strftime("%H:%M:%S")  # 🕒 เวลาปัจจุบัน
            cv2.putText(frame, f"Time: {current_time}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            total_tracked = len(self.metadata)
            currently_present = sum(1 for m in self.metadata.values() if m.get("present", False))
            cv2.putText(frame, f"Total Seen: {total_tracked}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, f"In Frame: {currently_present}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            for object_id, bbox in objects.items():
                sX, sY, eX, eY = bbox
                cv2.rectangle(frame, (sX, sY), (eX, eY), (0, 255, 0), 2)
                meta = self.metadata[object_id]
                total_s = int(meta["total_seconds"])
                cv2.putText(frame, f"ID {object_id} {total_s}s", (sX, sY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Person Counter & Timer", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        # Save CSV log
        rows = []
        for object_id, meta in self.metadata.items():
            rows.append({
                "object_id": object_id,
                "first_seen": datetime.fromtimestamp(meta["first_seen"]).isoformat(),
                "last_seen": datetime.fromtimestamp(meta["last_seen"]).isoformat(),
                "total_seconds": round(meta["total_seconds"], 2)
            })
        pd.DataFrame(rows).to_csv(self.save_csv, index=False)
        print(f"✅ บันทึกข้อมูลลงไฟล์ {self.save_csv} แล้ว")

# -------------------เร
# Run Example
# -------------------
if __name__ == "__main__":
    tracker = PersonCounterTracker(source=0, save_csv="people_log.csv", model_name='yolov5s')
    tracker.run()
