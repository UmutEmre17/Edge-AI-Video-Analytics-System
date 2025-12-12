import cv2
from inference.detector import Detector

def test_trt_engine_inference():
    det = Detector(
        backend="tensorrt",
        model_path="models/model_int8.engine",
        input_size=640,
    )

    img = cv2.imread("datasets/VisDrone/val/images/0000001_02999_d_0000005.jpg")
    assert img is not None

    det.warmup()
    outputs = det(img)

    assert isinstance(outputs, list)
    if outputs:
        o = outputs[0]
        assert o.score >= 0.0
        assert o.x2 > o.x1
        assert o.y2 > o.y1
