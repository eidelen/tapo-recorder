from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


PERSON_MIN_CONFIDENCE = 0.70


class YoloFilter:
    def __init__(self, classes):
        from ultralytics import YOLO

        self.model = YOLO("yolo26n.pt")
        requested = {name.strip().lower() for name in classes.split(",")}
        self.classes = {i: name for i, name in self.model.names.items() if name in requested}
        unknown = requested.difference(self.classes.values())
        if unknown:
            raise ValueError(f"Unknown YOLO classes: {', '.join(sorted(unknown))!r}")

    def process(self, filename, expected_frames):
        path = Path(filename)
        with TemporaryDirectory(dir=path.parent) as temp_dir:
            annotated = Path(temp_dir) / path.name
            capture = cv2.VideoCapture(str(path))
            writer = None
            labels = set()
            try:
                for _ in range(expected_frames):
                    ok, frame = capture.read()
                    if not ok:
                        raise OSError("Could not decode all recorded frames")
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*'MJPG'),
                                                 capture.get(cv2.CAP_PROP_FPS), (width, height))
                        if not writer.isOpened():
                            raise OSError("Could not create annotated video")
                    result = self.model(frame, classes=list(self.classes), verbose=False)[0]
                    boxes = result.boxes
                    for class_id, confidence, coords in zip(
                        boxes.cls.int().tolist(), boxes.conf.tolist(), boxes.xyxy.round().int().tolist()
                    ):
                        label = self.classes[class_id]
                        if label == "person" and confidence < PERSON_MIN_CONFIDENCE:
                            continue
                        labels.add(label)
                        x1, y1, x2, y2 = coords
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    writer.write(frame)
            finally:
                capture.release()
                if writer is not None:
                    writer.release()

            if labels:
                suffix = "-".join(sorted(labels))
                destination = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
                annotated.replace(destination)
                print(f"Stored clip: {destination}", flush=True)
            path.unlink()
            if not labels:
                print(f"Deleted clip (no matching detections): {path}", flush=True)
