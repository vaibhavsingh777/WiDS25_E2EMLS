import io

import numpy as np
import pytest
from PIL import Image

from plantdx.data.dataset import eval_transform
from plantdx.serve.preprocess import BadImage, decode, preprocess

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@pytest.mark.parametrize("size", [(256, 256), (640, 480), (300, 1000), (225, 224)])
def test_numpy_preprocess_matches_torchvision(size):
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    ref = eval_transform(224, MEAN, STD)(im).numpy()
    ours = preprocess(im, 224, MEAN, STD)
    assert ours.shape == ref.shape == (3, 224, 224)
    assert np.abs(ours - ref).max() < 1e-5


def test_decode_rejects_garbage():
    with pytest.raises(BadImage):
        decode(b"definitely not a jpeg")


def test_decode_applies_exif_rotation():
    im = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    assert decode(buf.getvalue()).size == (20, 40)


# --- dynamic batcher -----------------------------------------------------------------
import asyncio  # noqa: E402

from plantdx.serve.batcher import DynamicBatcher, QueueFull  # noqa: E402


def test_batcher_groups_concurrent_requests_and_preserves_order():
    sizes = []

    def infer(x):
        return x * 2

    async def go():
        b = DynamicBatcher(infer, max_batch=8, max_wait_ms=50, on_batch=lambda n, *_: sizes.append(n))
        b.start()
        outs = await asyncio.gather(*[b.submit(np.full(3, i, np.float32)) for i in range(20)])
        await b.stop()
        return outs

    outs = asyncio.run(go())
    assert [float(o[0]) for o in outs] == [2.0 * i for i in range(20)]
    assert max(sizes) == 8 and sum(sizes) == 20 and len(sizes) <= 4


def test_batcher_sheds_load_when_queue_full():
    async def go():
        b = DynamicBatcher(lambda x: x, max_batch=1, max_queue=2)  # not started: nothing drains
        t1 = asyncio.ensure_future(b.submit(np.zeros(1)))
        t2 = asyncio.ensure_future(b.submit(np.zeros(1)))
        await asyncio.sleep(0)
        with pytest.raises(QueueFull):
            await b.submit(np.zeros(1))
        t1.cancel()
        t2.cancel()

    asyncio.run(go())


def test_batcher_propagates_errors_and_keeps_running():
    calls = {"n": 0}

    def infer(x):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return x

    async def go():
        b = DynamicBatcher(infer, max_batch=4, max_wait_ms=1)
        b.start()
        with pytest.raises(RuntimeError, match="boom"):
            await b.submit(np.zeros(1))
        ok = await b.submit(np.ones(1))
        await b.stop()
        return ok

    assert float(asyncio.run(go())[0]) == 1.0


# --- HTTP API (tiny synthetic ONNX model) -----------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    import json

    import onnx
    from fastapi.testclient import TestClient
    from onnx import TensorProto, helper

    n_cls = 3
    w = np.zeros((3, n_cls), np.float32)
    w[1, 0] = 50.0  # class 0 logit driven by the (normalised) green channel
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["p"]),
            helper.make_node("Flatten", ["p"], ["f"]),
            helper.make_node("MatMul", ["f", "W"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", n_cls])],
        [helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, tmp_path / "model_int8.onnx")
    onnx.save(model, tmp_path / "model_fp32.onnx")
    meta = {
        "classes": ["Tomato___healthy", "Tomato___Late_blight", "Corn_(maize)___Common_rust_"],
        "img_size": 32,
        "mean": [0.5] * 3,
        "std": [0.5] * 3,
        "temperature": 1.0,
        "abstain_below": 0.6,
        "model_name": "tiny",
        "int8_sha256": "abc123",
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setenv("PLANTDX_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("PLANTDX_VARIANT", raising=False)
    from plantdx.serve.app import app

    with TestClient(app) as c:
        yield c


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="PNG")
    return buf.getvalue()


def test_predict_endpoint(client):
    r = client.post("/v1/predict", files={"file": ("leaf.png", _png((20, 220, 20)), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] == "Tomato___healthy" and body["crop"] == "Tomato"
    assert body["confidence"] > 0.99 and body["abstain"] is False
    assert len(body["top_k"]) == 3


def test_fp32_variant_is_selected_by_default(client):
    assert client.get("/v1/model").json()["variant"] == "fp32"


def test_low_confidence_abstains(client):
    r = client.post("/v1/predict", files={"file": ("x.png", _png((0, 0, 0)), "image/png")})
    assert r.json()["abstain"] is True and r.json()["message"]


def test_bad_upload_is_422_and_health_metrics(client):
    r = client.post("/v1/predict", files={"file": ("x.png", b"garbage", "image/png")})
    assert r.status_code == 422
    assert client.get("/readyz").json()["status"] == "ready"
    m = client.get("/metrics").text
    assert 'plantdx_requests_total{status="bad_image"}' in m


def test_leaf_upload_page(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'type="file"' in page.text
    assert "/v1/predict" in page.text
