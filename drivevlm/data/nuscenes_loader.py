from pathlib import Path
from typing import Dict, Iterator, List, Optional

from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Camera


class NuScenesImageIterator:
    def __init__(self, dataset_dir: str, split: str = "mini", max_samples: Optional[int] = None) -> None:
        # Expect dataset_dir to be the parent dir containing samples/, sweeps/, v1.0-mini/
        self.dataset_dir = Path(dataset_dir)
        version = "v1.0-mini" if split == "mini" else split
        self.nusc = NuScenes(version=version, dataroot=str(self.dataset_dir))
        self._samples = self.nusc.sample
        self._max = max_samples

    def total(self) -> int:
        return min(len(self._samples), self._max) if self._max else len(self._samples)

    def __iter__(self) -> Iterator[Dict]:
        count = 0
        for sample in self._samples:
            if self._max is not None and count >= self._max:
                break
            cam_token = sample["data"]["CAM_FRONT"]
            sd = self.nusc.get("sample_data", cam_token)
            img_path = Path(self.nusc.get_sample_data_path(cam_token))
            image = Image.open(img_path).convert("RGB")

            yield {
                "image": image,
                "sample_token": sample["token"],
                "scene_token": sample["scene_token"],
                "camera": "CAM_FRONT",
                "timestamp": sd["timestamp"],
            }
            count += 1



