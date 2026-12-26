"""Fetch the detector (42 MB): python -m queuesight.download [--benchmark]

--benchmark also fetches three MOT17 videos (464 MB, CC BY-NC-SA 3.0).
"""

import shutil
import sys
import urllib.request

from .detector import MODEL_DIR

HUB = "https://huggingface.co"
MOT = f"{HUB}/datasets/trackbench/mot17/resolve/main"
DETECTOR = {
    "dfine-s/model.onnx": f"{HUB}/onnx-community/dfine_s_coco-ONNX/resolve/main/onnx/model.onnx"
}
BENCHMARK = {
    "mot17/boxes.parquet": f"{MOT}/annotations/boxes.parquet",
    "mot17/index_full.parquet": f"{MOT}/frames/index_full.parquet",
    **{f"mot17/MOT17-{n}.tar": f"{MOT}/frames/MOT17-{n}.tar" for n in ("02", "04", "09")},
}

if __name__ == "__main__":
    for name, url in (DETECTOR | (BENCHMARK if "--benchmark" in sys.argv else {})).items():
        target = MODEL_DIR / name
        if target.exists():
            print(f"have {name}")
            continue
        print(f"get  {name}", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")  # never leave half a file behind
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)
        partial.replace(target)
    print(f"Files are in {MODEL_DIR}")
