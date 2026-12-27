"""Check the active pipeline's model contracts and machine-readable predictions."""

import argparse
import json

import cv2

from src.models import MODELS
from src.pipeline import SAMPLE, RoadGuard
from src.road_scene import NO_ROAD

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", default=str(SAMPLE))
    parser.add_argument("--version", choices=MODELS)
    args = parser.parse_args()
    engine = RoadGuard(version=args.version)
    print(engine.model.path.name, engine.detector.layout)
    sessions = [engine.scene.session, engine.detector.session]
    if engine.pavement:
        sessions.append(engine.pavement.session)
    for session in sessions:
        print(session.get_providers()[0])
        for tensor in session.get_inputs() + session.get_outputs():
            print(tensor.name, tensor.shape, tensor.type)
    frame = cv2.imread(args.image)
    if frame is None:
        parser.error("Cannot decode this photo.")
    result = engine.analyze(frame, photo=True, zoom=engine.model.photo_zoom)
    print(json.dumps([p.public() for p in result.potholes], indent=2) if result.road else NO_ROAD)
