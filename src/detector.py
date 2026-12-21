from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .runtime import create_session

CLASS_NAMES = {0: "Speed-breaker", 1: "Pothole", 2: "Unpaved Road"}


class RoadHazardDetector:
    def __init__(
        self, model_path: str = "models/best_v2.onnx", imgsz: int | None = None, prefer_gpu: bool = True
    ):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found at: {path.resolve()}")
        self.model_path = str(path)
        self.names = CLASS_NAMES
        self.lock = Lock()
        self.session = create_session(self.model_path, prefer_gpu)
        self.provider = self.session.get_providers()[0]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        in_h = inp.shape[2] if len(inp.shape) >= 4 else 640
        self.imgsz = int(in_h) if isinstance(in_h, int) else int(imgsz or 640)
        hw = {"CUDAExecutionProvider": "ONNX-CUDA", "DmlExecutionProvider": "ONNX-DirectML"}.get(
            self.provider, "ONNX-CPU"
        )
        self.backend = f"{hw} ({self.imgsz}px)"

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = round(w * r), round(h * r)
        dw, dh = (self.imgsz - nw) / 2.0, (self.imgsz - nh) / 2.0
        if (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            img,
            round(dh - 0.1),
            round(dh + 0.1),
            round(dw - 0.1),
            round(dw + 0.1),
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return padded, r, dw, dh

    def _infer_raw(
        self,
        img: np.ndarray,
        conf: float,
        classes: list[int] | None,
        class_thresholds: dict[int, float] | None,
    ):
        oh, ow = img.shape[:2]
        padded, r, dw, dh = self._letterbox(img)
        blob = np.expand_dims(
            np.transpose(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB), (2, 0, 1)).astype(np.float32) / 255.0,
            0,
        )
        with self.lock:
            preds = np.squeeze(self.session.run(None, {self.input_name: blob})[0], axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        boxes_xywh, scores = preds[:, :4], preds[:, 4:]
        cids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(scores)), cids]
        thr = (
            np.array([class_thresholds.get(int(c), conf) for c in cids], dtype=np.float32)
            if class_thresholds
            else conf
        )
        keep = confs >= thr
        if classes is not None:
            keep &= np.isin(cids, classes)
        if not np.any(keep):
            return np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int32)
        b, confs, cids = boxes_xywh[keep], confs[keep].astype(np.float32), cids[keep].astype(np.int32)
        x1 = np.clip((b[:, 0] - b[:, 2] / 2.0 - dw) / r, 0, ow)
        y1 = np.clip((b[:, 1] - b[:, 3] / 2.0 - dh) / r, 0, oh)
        x2 = np.clip((b[:, 0] + b[:, 2] / 2.0 - dw) / r, 0, ow)
        y2 = np.clip((b[:, 1] + b[:, 3] / 2.0 - dh) / r, 0, oh)
        return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32), confs, cids

    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: list[int] | None = None,
        class_thresholds: dict[int, float] | None = None,
        horizon_zoom: bool = False,
    ) -> list[dict]:
        h, w = frame.shape[:2]
        ab, ac, aid = [], [], []
        b, c, cid = self._infer_raw(frame, conf, classes, class_thresholds)
        if len(b):
            ab.append(b)
            ac.append(c)
            aid.append(cid)
        if horizon_zoom and min(h, w) >= 240:
            y1t, y2t = int(h * 0.25), int(h * 0.85)
            for tx1, ty1, tx2, ty2 in ((0, y1t, int(w * 0.60), y2t), (int(w * 0.40), y1t, w, y2t)):
                crop = frame[ty1:ty2, tx1:tx2]
                if crop.size == 0:
                    continue
                tb, tc, tcid = self._infer_raw(crop, conf, classes, class_thresholds)
                if len(tb):
                    tb[:, [0, 2]] += tx1
                    tb[:, [1, 3]] += ty1
                    ab.append(tb)
                    ac.append(tc)
                    aid.append(tcid)
        if not ab:
            return []
        xyxy, confs, cids = np.concatenate(ab), np.concatenate(ac), np.concatenate(aid)
        dets: list[dict] = []
        valid = np.isfinite(xyxy).all(axis=1) & ((xyxy[:, 2:] - xyxy[:, :2]) >= 2).all(axis=1)
        for cid in np.unique(cids):
            idx = np.where((cids == cid) & valid)[0]
            if not len(idx):
                continue
            cboxes = [
                [
                    float(xyxy[i, 0]),
                    float(xyxy[i, 1]),
                    float(xyxy[i, 2] - xyxy[i, 0]),
                    float(xyxy[i, 3] - xyxy[i, 1]),
                ]
                for i in idx
            ]
            cscores = [float(confs[i]) for i in idx]
            kept = cv2.dnn.NMSBoxes(cboxes, cscores, 0.0, float(iou))
            if len(kept) > 0:
                for k in np.array(kept).flatten():
                    oi = idx[int(k)]
                    dets.append(
                        {
                            "class_id": int(cid),
                            "class_name": self.names.get(int(cid), str(cid)),
                            "confidence": float(confs[oi]),
                            "bbox": (
                                int(xyxy[oi, 0]),
                                int(xyxy[oi, 1]),
                                int(xyxy[oi, 2]),
                                int(xyxy[oi, 3]),
                            ),
                        }
                    )
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        return dets
