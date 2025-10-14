from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
from PIL import Image

try:
    import decord
    from decord import VideoReader
    decord.bridge.set_bridge('native')
except Exception:  # decord optional; we will fallback to imageio
    VideoReader = None

try:
    import imageio.v3 as iio
except Exception:
    iio = None

from datasets import load_dataset


class NexarVideoIterator:
    def __init__(
        self,
        split: str = "train",
        max_samples: Optional[int] = None,
        frame_strategy: str = "center",  # center | event
        hf_cache_dir: Optional[str] = None,
    ) -> None:
        load_kwargs = {}
        if hf_cache_dir:
            load_kwargs["cache_dir"] = hf_cache_dir
        
        # Load dataset without trust_remote_code since it's deprecated
        self.ds = load_dataset(
            "nexar-ai/nexar_collision_prediction", 
            split=split, 
            **load_kwargs
        )
        self._max = max_samples
        self.frame_strategy = frame_strategy

    def total(self) -> int:
        return min(len(self.ds), self._max) if self._max else len(self.ds)

    def _read_frame_decord(self, path: str, frame_idx: int) -> Optional[Image.Image]:
        if VideoReader is None:
            return None
        try:
            vr = VideoReader(path)
            frame_idx = int(max(0, min(frame_idx, len(vr) - 1)))
            frame = vr[frame_idx].asnumpy()
            return Image.fromarray(frame)
        except Exception as e:
            print(f"Decord error for {path}: {e}")
            return None

    def _read_frame_imageio(self, path: str, frame_idx: int) -> Optional[Image.Image]:
        if iio is None:
            return None
        try:
            meta = iio.immeta(path)
            fps = meta.get("fps") or meta.get("frames_per_second") or 30
        except Exception:
            fps = 30
        try:
            # imageio.v3 can seek by index using iio.imread with index argument
            frame = iio.imread(path, index=frame_idx)
            if isinstance(frame, np.ndarray):
                return Image.fromarray(frame)
        except Exception:
            pass
        # Fallback: read first frame
        try:
            frame = iio.imread(path, index=0)
            if isinstance(frame, np.ndarray):
                return Image.fromarray(frame)
        except Exception:
            pass
        return None

    def __iter__(self) -> Iterator[Dict]:
        count = 0
        for item in self.ds:
            if self._max is not None and count >= self._max:
                break
                
            # Handle different video field formats
            video_path = None
            if "video" in item:
                video_info = item["video"]
                if isinstance(video_info, dict) and "path" in video_info:
                    video_path = video_info["path"]
                elif isinstance(video_info, str):
                    video_path = video_info
                elif hasattr(video_info, 'path'):
                    video_path = video_info.path
            
            if not video_path:
                print(f"Skipping item {count}: no video path found")
                count += 1
                continue

            print(f"Processing video {count}: {video_path}")

            label = item.get("label")
            time_of_event = item.get("time_of_event")  # seconds
            time_of_alert = item.get("time_of_alert")
            fps = 30.0
            num_frames = None

            frame_idx = 0
            img: Optional[Image.Image] = None
            
            # Try to estimate frame index via decord
            if VideoReader is not None:
                try:
                    vr = VideoReader(video_path)
                    num_frames = len(vr)
                    try:
                        fps = float(vr.get_avg_fps())
                    except Exception:
                        fps = 30.0
                    if self.frame_strategy == "event" and isinstance(time_of_event, (int, float)):
                        frame_idx = int(max(0, min(int(time_of_event * fps), num_frames - 1)))
                    else:
                        frame_idx = num_frames // 2
                    img = Image.fromarray(vr[frame_idx].asnumpy())
                    print(f"Successfully extracted frame {frame_idx}/{num_frames} using decord")
                except Exception as e:
                    print(f"Decord failed for {video_path}: {e}")
                    img = None

            if img is None:
                # fallback to imageio
                if self.frame_strategy == "event" and isinstance(time_of_event, (int, float)):
                    frame_idx = int(time_of_event * fps)
                else:
                    frame_idx = 0
                img = self._read_frame_imageio(video_path, frame_idx)
                if img:
                    print(f"Successfully extracted frame using imageio")

            if img is None:
                print(f"Skipping {video_path}: could not extract frame")
                count += 1
                continue

            yield {
                "image": img,
                "video_path": video_path,
                "label": label,
                "time_of_event": time_of_event,
                "time_of_alert": time_of_alert,
                "metadata": {
                    k: item.get(k)
                    for k in ("light_conditions", "weather", "scene")
                    if k in item
                },
            }
            count += 1


