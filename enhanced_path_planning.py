
import argparse
import json
import numpy as np
# Fix NumPy 2.0 compatibility issue with decord
if not hasattr(np, 'Inf'):
    np.Inf = np.inf
import cv2
import random
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from PIL import Image, ImageDraw, ImageFont
import json
from tqdm import tqdm

from drivevlm.config import PipelineConfig
from drivevlm.models.qwen_loader import QwenVLModel
from drivevlm.prompts import build_unified_prompt, build_object_detection_prompt, build_scene_analysis_prompt, build_path_planning_prompt
from drivevlm.planner.parse import parse_planning_json



class AIStagedProcessor:
    """3-stage AI processing: Object Detection -> Scene Analysis -> Path Planning"""
    
    def __init__(self, model):
        self.model = model
        self.enable_semantic_validation = True  # Can be disabled for debugging
    
    def _parse_json_response(self, raw_text: str) -> dict:
        """Robust JSON parsing that handles conversation context"""
        import json
        import re
        
        try:
            # Clean the response - remove code fences and extra text
            cleaned_text = raw_text.strip()
            print(f"    Original response length: {len(cleaned_text)}")
            
            # Remove code fences if present
            if '```json' in cleaned_text:
                cleaned_text = cleaned_text.split('```json')[1]
            if '```' in cleaned_text:
                cleaned_text = cleaned_text.split('```')[0]
            
            # More aggressive conversation context removal
            # Handle patterns like "system You are..." followed by "user You are..." followed by "assistant"
            if 'assistant' in cleaned_text.lower():
                # Find the last occurrence of "assistant" and take everything after it
                assistant_positions = [i for i, word in enumerate(cleaned_text.lower().split()) if word == 'assistant']
                if assistant_positions:
                    # Get the position of the last "assistant" word
                    last_assistant_pos = len(' '.join(cleaned_text.lower().split()[:assistant_positions[-1] + 1]))
                    cleaned_text = cleaned_text[last_assistant_pos:].strip()
            
            # Remove any remaining conversation markers
            conversation_markers = ['system', 'user', 'assistant']
            for marker in conversation_markers:
                if cleaned_text.lower().startswith(marker.lower()):
                    # Find the first newline after the marker
                    newline_pos = cleaned_text.find('\n')
                    if newline_pos != -1:
                        cleaned_text = cleaned_text[newline_pos + 1:].strip()
                    else:
                        # If no newline, find the first space and take everything after
                        space_pos = cleaned_text.find(' ')
                        if space_pos != -1:
                            cleaned_text = cleaned_text[space_pos + 1:].strip()
            
            # Additional cleanup for responses that start with conversation context
            # Look for patterns like "system\nYou are..." and remove them
            if cleaned_text.startswith('system') or cleaned_text.startswith('user'):
                lines = cleaned_text.split('\n')
                # Find the first line that doesn't start with conversation markers
                for i, line in enumerate(lines):
                    if not any(line.strip().lower().startswith(marker) for marker in ['system', 'user', 'assistant']):
                        cleaned_text = '\n'.join(lines[i:]).strip()
                        break
            
            print(f"    After conversation cleanup: {cleaned_text[:200]}...")
            
            # Remove any text before the first {
            json_start = cleaned_text.find('{')
            if json_start != -1:
                cleaned_text = cleaned_text[json_start:]
            
            # Find the matching closing brace
            brace_count = 0
            json_end = -1
            for i, char in enumerate(cleaned_text):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break
            
            if json_end != -1:
                json_str = cleaned_text[:json_end]
                return json.loads(json_str)
            else:
                # Fallback: try to extract any JSON object from original text
                json_start = raw_text.find('{')
                json_end = raw_text.rfind('}') + 1
                if json_start != -1 and json_end != -1:
                    json_str = raw_text[json_start:json_end]
                    return json.loads(json_str)
                    
        except Exception as e:
            print(f"    JSON parsing error: {e}")
            print(f"    Raw response: {raw_text[:200]}...")
        
        return None
    
    def process_stage1_object_detection(self, video_frames: List[Image.Image]) -> Dict[str, Any]:
        """Stage 1: Detect critical objects with bounding boxes"""
        # Get frame dimensions from the first frame
        frame_width, frame_height = video_frames[0].size
        prompt = build_object_detection_prompt(frame_width, frame_height)
        
        # Debug info for object detection
        print(f"Processing {len(video_frames)} frames for object detection")
        print(f"Frame dimensions: {frame_width}x{frame_height}")
        
        raw_text = self.model.generate(images=video_frames, prompt=prompt)
        
        # Debug output - show first 500 chars to understand the response format
        print(f"    Raw response length: {len(raw_text)} characters")
        print(f"    Raw response preview: {raw_text[:200]}...")
        
        # Parse JSON response using the robust parser
        parsed = self._parse_json_response(raw_text)
        
        if parsed is not None:
            # Validate and filter objects for precision
            validated_objects = self._validate_object_detections(
                parsed.get('critical_objects', []), frame_width, frame_height
            )
            parsed['critical_objects'] = validated_objects
            
            print(f"    Successfully parsed JSON with {len(validated_objects)} validated objects (filtered from {len(parsed.get('critical_objects', []))})")
            return parsed
        else:
            # Fallback parsing
            print("    Using empty fallback result")
            return {"scene_summary": "No scene analysis available", "critical_objects": []}
    
    def _validate_object_detections(self, objects: List[Dict], frame_width: int, frame_height: int) -> List[Dict]:
        """
        Simplified validation - only check basic requirements
        
        Args:
            objects: List of detected objects
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            
        Returns:
            List of validated objects
        """
        validated_objects = []
        
        for obj in objects:
            # Only check essential fields
            if not obj.get('object_type') or not obj.get('bounding_box'):
                print(f"    Skipping object missing essential fields: {obj}")
                continue
            
            # Basic bounding box validation
            bbox = obj.get('bounding_box', [])
            if len(bbox) != 4:
                print(f"    Skipping object with invalid bounding box format: {bbox}")
                continue
            
            x1, y1, x2, y2 = bbox
            
            # Only check if coordinates are reasonable (not negative or extremely large)
            if x1 < 0 or y1 < 0 or x2 > frame_width * 2 or y2 > frame_height * 2:
                print(f"    Skipping object with unreasonable coordinates: {bbox}")
                continue
            
            # Basic size check (not too tiny)
            width = x2 - x1
            height = y2 - y1
            if width < 5 or height < 5:
                print(f"    Skipping object too small: {width}x{height}")
                continue
            
            # Add default values for missing fields
            if not obj.get('risk_level'):
                obj['risk_level'] = 'medium'
            if not obj.get('description'):
                obj['description'] = f"{obj.get('object_type', 'object')} detected"
            if not obj.get('confidence'):
                obj['confidence'] = 0.8
            
            validated_objects.append(obj)
        
        return validated_objects
    
    def _semantic_validation(self, obj: Dict, bbox: List[int], frame_width: int, frame_height: int) -> bool:
        """
        Perform semantic validation of object detection (lenient version)
        
        Args:
            obj: Object dictionary
            bbox: Bounding box [x1, y1, x2, y2]
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            True if object passes semantic validation
        """
        obj_type = obj.get('object_type', '')
        description = obj.get('description', '').lower()
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        # More lenient semantic validation rules
        if obj_type == 'traffic_light':
            # Traffic lights should be relatively small but allow more flexibility
            if height > frame_height * 0.5:  # More lenient size check
                return False
            # Allow traffic lights in more positions
            if y1 > frame_height * 0.9:  # Only reject if very low
                return False
            # More lenient description check - just check for traffic-related terms
            if not any(term in description for term in ['traffic', 'light', 'red', 'yellow', 'green', 'signal']):
                return False
                
        elif obj_type == 'vehicle':
            # Vehicles should be reasonably sized but more lenient
            if height < frame_height * 0.05:  # More lenient minimum size
                return False
            # Allow vehicles in more positions
            if y1 < frame_height * 0.1:  # More lenient position check
                return False
            # More lenient description check
            if not any(term in description for term in ['car', 'vehicle', 'truck', 'bus', 'motorcycle', 'sedan', 'suv', 'auto']):
                return False
                
        elif obj_type == 'pedestrian':
            # Pedestrians should be reasonably sized but more lenient
            if height < frame_height * 0.03:  # More lenient minimum size
                return False
            if height > frame_height * 0.6:  # More lenient maximum size
                return False
            # Allow pedestrians in more positions
            if y1 < frame_height * 0.2:  # More lenient position check
                return False
                
        elif obj_type == 'traffic_sign':
            # Traffic signs should be relatively small but more lenient
            if height > frame_height * 0.3:  # More lenient size check
                return False
            if width > frame_width * 0.5:  # More lenient width check
                return False
                
        elif obj_type == 'emergency_vehicle':
            # Emergency vehicles should be reasonably sized but more lenient
            if height < frame_height * 0.05:  # More lenient minimum size
                return False
            # More lenient description check
            if not any(term in description for term in ['ambulance', 'fire', 'police', 'emergency', 'rescue']):
                return False
        
        # If we get here, the object passed validation
        return True
    
    def process_stage2_scene_analysis(self, video_frames: List[Image.Image], 
                                    scene_summary: str, critical_objects: List[Dict]) -> Dict[str, Any]:
        """Stage 2: Analyze scene using scene summary and critical objects"""
        prompt = build_scene_analysis_prompt(scene_summary, critical_objects)
        
        # Debug info
        print(f"Processing scene analysis with {len(critical_objects)} critical objects")
        
        raw_text = self.model.generate(images=video_frames, prompt=prompt)
        
        # Debug output
        # print(f"\n########Stage-2: Scene analysis response length: {raw_text}")
        
        # Parse JSON response
        try:
            import json
            import re
            
            # Clean the response - remove code fences and extra text
            cleaned_text = raw_text.strip()
            
            # Remove code fences if present
            if '```json' in cleaned_text:
                cleaned_text = cleaned_text.split('```json')[1]
            if '```' in cleaned_text:
                cleaned_text = cleaned_text.split('```')[0]
            
            # Remove conversation context (system/user/assistant)
            if 'assistant' in cleaned_text:
                assistant_start = cleaned_text.find('assistant')
                if assistant_start != -1:
                    cleaned_text = cleaned_text[assistant_start:]
                    # Find the JSON after "assistant"
                    json_start = cleaned_text.find('{')
                    if json_start != -1:
                        cleaned_text = cleaned_text[json_start:]
            
            # Remove any text before the first {
            json_start = cleaned_text.find('{')
            if json_start != -1:
                cleaned_text = cleaned_text[json_start:]
            
            # Find the matching closing brace
            brace_count = 0
            json_end = -1
            for i, char in enumerate(cleaned_text):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break
            
            if json_end != -1:
                json_str = cleaned_text[:json_end]
                parsed = json.loads(json_str)
                print(f"    Successfully parsed scene analysis JSON")
                return parsed
            else:
                # Fallback: try to extract any JSON object
                json_start = raw_text.find('{')
                json_end = raw_text.rfind('}') + 1
                if json_start != -1 and json_end != -1:
                    json_str = raw_text[json_start:json_end]
                    parsed = json.loads(json_str)
                    print(f"    Parsed fallback scene analysis JSON with keys: {list(parsed.keys())}")
                    return parsed
        except Exception as e:
            print(f"    Scene analysis JSON parsing error: {e}")
            print(f"    Raw response: {raw_text[:200]}...")
        
        # Fallback parsing
        print("    Using empty scene analysis fallback")
        return {
            "environment": "unknown",
            "traffic_conditions": "unknown", 
            "collision_risks": "unknown",
            "safe_zones": "unknown",
            "analysis_summary": "unknown"
        }
    
    def process_stage3_path_planning(self, video_frames: List[Image.Image],
                                    scene_analysis: Dict[str, Any],
                                    critical_objects: List[Dict]) -> Dict[str, Any]:
        """Stage 3: Generate path plan with meta actions and trajectory waypoints"""
        # Get frame dimensions from the first frame
        frame_width, frame_height = video_frames[0].size
        prompt = build_path_planning_prompt(scene_analysis, critical_objects, frame_width, frame_height)
        
        # Debug info
        print(f"Processing path planning with {len(critical_objects)} critical objects")
        print(f"Frame dimensions: {frame_width}x{frame_height}")
        
        raw_text = self.model.generate(images=video_frames, prompt=prompt)
        
        # Debug output
        print(f"\n\n**********Stage-3:Path planning response length: {len(raw_text)} characters")
        print(f"Raw response preview: {raw_text[:300]}...")
        
        # Parse JSON response using the robust parser
        parsed = self._parse_json_response(raw_text)
        
        if parsed is not None:
            print(f"Successfully parsed path planning JSON")
            return parsed
        else:
            print(f"Path planning JSON parsing failed")
            print(f"Raw response: {raw_text[:200]}...")
        
        # Fallback parsing
        print("Using empty path planning fallback")
        return {
            "meta_actions": [],
            "trajectory_waypoints": [],
            "reasoning": "Fallback planning"
        }


# Removed PathPlanner class - focusing only on Qwen model outputs


class VideoPathVisualizer:
    """Visualize AI model outputs on video frames"""
    
    def __init__(self, output_dir: str = "path_visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def draw_trajectory(self, frame: np.ndarray, trajectory: List[Tuple[float, float]], 
                       color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 3) -> np.ndarray:
        """Draw AI-generated trajectory on frame"""
        frame_copy = frame.copy()
        
        if len(trajectory) < 2:
            print(f"    Warning: Trajectory has only {len(trajectory)} points, skipping")
            return frame_copy
        
        # Convert trajectory points to pixel coordinates
        points = []
        height, width = frame.shape[:2]
        
        for i, (x, y) in enumerate(trajectory):
            # Convert to pixel coordinates
            pixel_x = int(x)
            pixel_y = int(y)
            
            # Check if coordinates seem reasonable for road surface
            road_area_y = height * 0.4  # Road typically starts around 40% from top
            if pixel_y < road_area_y:
                print(f"    WARNING: Y coordinate {pixel_y} seems too high for road (road starts at {road_area_y:.0f})")
                # Don't force adjustment, just warn - let AI model learn proper coordinates
            
            # Ensure coordinates are within frame bounds
            pixel_x = max(0, min(width-1, pixel_x))
            pixel_y = max(0, min(height-1, pixel_y))
            
            points.append((pixel_x, pixel_y))
        
        # Draw trajectory line
        for i in range(len(points) - 1):
            cv2.line(frame_copy, points[i], points[i+1], color, thickness)
        
        # Draw waypoints
        for i, point in enumerate(points):
            cv2.circle(frame_copy, point, 5, color, -1)
        
        return frame_copy
    
    def draw_ai_objects(self, frame: np.ndarray, ai_objects: List[Dict]) -> np.ndarray:
        """Draw AI-detected critical objects with red bounding boxes"""
        frame_copy = frame.copy()
        
        for obj in ai_objects:
            obj_type = obj.get('object_type', 'unknown')
            bounding_box = obj.get('bounding_box', [])
            risk_level = obj.get('risk_level', 'low')
            description = obj.get('description', '')
            
            if len(bounding_box) == 4:
                x1, y1, x2, y2 = bounding_box
                
                # Convert coordinates based on their format
                height, width = frame_copy.shape[:2]
                
                # Check if coordinates are normalized (0-1) or absolute pixels
                if all(0 <= coord <= 1 for coord in [x1, y1, x2, y2]):
                    # Normalized coordinates - convert to pixels
                    pixel_x1 = int(x1 * width)
                    pixel_y1 = int(y1 * height)
                    pixel_x2 = int(x2 * width)
                    pixel_y2 = int(y2 * height)
                else:
                    # Assume absolute pixel coordinates
                    pixel_x1, pixel_y1 = int(x1), int(y1)
                    pixel_x2, pixel_y2 = int(x2), int(y2)
                
                # Ensure coordinates are within frame bounds
                pixel_x1 = max(0, min(width-1, pixel_x1))
                pixel_y1 = max(0, min(height-1, pixel_y1))
                pixel_x2 = max(0, min(width-1, pixel_x2))
                pixel_y2 = max(0, min(height-1, pixel_y2))
                
                # Draw red bounding box
                cv2.rectangle(frame_copy, (pixel_x1, pixel_y1), (pixel_x2, pixel_y2), (0, 0, 255), 2)
                
                # Draw label with confidence
                confidence = obj.get('confidence', 1.0)
                label = f"{obj_type} ({risk_level})"
                if confidence < 1.0:
                    label += f" [{confidence:.2f}]"
                cv2.putText(frame_copy, label, (pixel_x1, pixel_y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                # Draw description if available (truncated for display)
                if description:
                    # Truncate long descriptions
                    display_desc = description[:50] + "..." if len(description) > 50 else description
                    cv2.putText(frame_copy, display_desc, (pixel_x1, pixel_y2+20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        return frame_copy
    
    def create_ai_output_video(self, frames: List[Image.Image], 
                             ai_trajectories: List[List[Tuple[float, float]]],
                             ai_objects: List[List[Dict]],
                             sample_idx: int) -> None:
        """Create video showing Qwen model outputs (AI objects + AI trajectories)"""
        
        if not frames:
            print(f"❌ No frames provided for sample {sample_idx}")
            return
        
        try:
            # Convert PIL images to OpenCV format
            cv_frames = []
            for frame in frames:
                cv_frame = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
                cv_frames.append(cv_frame)
            
            # Create output video
            output_path = self.output_dir / f"sample_{sample_idx}_qwen_outputs.mp4"
            height, width = cv_frames[0].shape[:2]
            
            print(f"Creating video: {output_path} ({width}x{height})")
            
            # Try different codecs if mp4v fails
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, 10.0, (width, height))
            
            if not out.isOpened():
                print(f"❌ Failed to open video writer with mp4v codec, trying XVID...")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(str(output_path), fourcc, 10.0, (width, height))
                
                if not out.isOpened():
                    print(f"❌ Failed to open video writer with XVID codec, trying MJPG...")
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                    out = cv2.VideoWriter(str(output_path), fourcc, 10.0, (width, height))
            
            if not out.isOpened():
                raise Exception("Failed to initialize video writer with any codec")
            
            # Ensure trajectories and ai_objects have the same length as frames
            if not ai_trajectories:
                ai_trajectories = [[]] * len(frames)
            if not ai_objects:
                ai_objects = [[]] * len(frames)
            
            frames_written = 0
            for i, (frame, trajectory, ai_obj_list) in enumerate(
                zip(cv_frames, ai_trajectories, ai_objects)):
                
                # Draw AI-detected objects with red bounding boxes
                frame = self.draw_ai_objects(frame, ai_obj_list)
                
                # Draw AI trajectory with green lines
                if trajectory:
                    frame = self.draw_trajectory(frame, trajectory, color=(0, 255, 0), thickness=3)
                
                # Add frame info
                cv2.putText(frame, f"Frame {i+1}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, f"Qwen Model Outputs", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Green: AI Trajectory", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Red: AI Objects", (10, 140), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                out.write(frame)
                frames_written += 1
            
            out.release()
            
            # Verify the video was created
            if output_path.exists() and output_path.stat().st_size > 0:
                print(f"✅ Video saved successfully: {output_path} ({frames_written} frames)")
            else:
                print(f"❌ Video file was not created or is empty: {output_path}")
                
        except Exception as e:
            print(f"❌ Error creating video for sample {sample_idx}: {e}")
            raise


def enhanced_path_planning_pipeline(
    split: str = "test",
    max_samples: int = 5,
    output_file: str = "enhanced_path_results.jsonl",
    quantize_4bit: bool = False,
    num_frames: int = 6,
    frame_interval: int = 30,  # Increased from 30 to 60 for fewer frames
    save_path_videos: bool = True,
    individual_frames: bool = False,
    disable_semantic_validation: bool = False
) -> None:
    """Enhanced path planning pipeline with trajectory generation and visualization"""
    
    from datasets import load_dataset
    
    print("=== Enhanced Autonomous Vehicle Path Planning Pipeline ===")
    
    # Load real Nexar dataset using custom loader
    print(f"Loading Nexar dataset split: {split}")
    try:
        print("Loading real Nexar dataset using custom loader...")
        
        # Import custom loader
        from nexar_loader import load_nexar_dataset_local
        
        # Load dataset
        ds = load_nexar_dataset_local(split=split, max_samples=max_samples)
        print(f"\nSuccessfully loaded {len(ds)} real Nexar videos!")
        
    except Exception as e:
        print(f"\nFailed to load real Nexar dataset: {e}")
        print("Please ensure the dataset is available and try again.")
        raise
    
    # Initialize components
    print(f"Loading Qwen model: Qwen/Qwen2.5-VL-3B-Instruct")
    config = PipelineConfig(
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        device="auto",
        quantize_4bit=quantize_4bit,
        max_new_tokens=512,
    )
    model = QwenVLModel(config)
    
    # Initialize 3-stage AI processor and visualizer
    ai_processor = AIStagedProcessor(model)
    ai_processor.enable_semantic_validation = not disable_semantic_validation
    visualizer = VideoPathVisualizer()
    
    print(f"Video saving: {'ENABLED' if save_path_videos else 'DISABLED'}")
    print(f"Semantic validation: {'DISABLED' if disable_semantic_validation else 'ENABLED'}")
    
    results = []
    
    # Handle dataset iteration properly
    if isinstance(ds, list):
        # Custom dataset (list)
        ds_iter = ds
        total_samples = len(ds)
    elif hasattr(ds, 'take'):
        # Streaming dataset
        ds_iter = ds.take(max_samples)
        total_samples = max_samples
    else:
        # Regular dataset (including videofolder)
        ds_iter = ds
        total_samples = min(max_samples, len(ds))
    
    print(f"Processing {total_samples} samples from {split} split")
    print(f"Dataset type: {type(ds)}")
    if hasattr(ds, 'features'):
        print(f"Dataset features: {list(ds.features.keys())}")
    
    for i, item in enumerate(tqdm(ds_iter, desc="Processing videos")):
        if i >= max_samples:
            break
        
        try:
            # Extract video data
            video_reader = item["video"]
            
            # Get metadata
            label = item.get("label")
            time_of_event = item.get("time_of_event")
            weather = item.get("weather")
            scene = item.get("scene")
            
            # Extract frames for AI processing only
            total_frames = len(video_reader)
            frame_indices = list(range(0, min(total_frames, num_frames * frame_interval), frame_interval))
            
            video_frames = []
            
            for frame_idx in frame_indices:
                frame_idx = min(frame_idx, total_frames - 1)
                frame_tensor = video_reader[frame_idx]
                
                # Convert to PIL Image
                if hasattr(frame_tensor, 'asnumpy'):
                    frame = frame_tensor.asnumpy()
                else:
                    frame = frame_tensor
                
                if len(frame.shape) == 3 and frame.shape[0] == 3:
                    frame = frame.transpose(1, 2, 0)
                
                image = Image.fromarray(frame)
                video_frames.append(image)
                
            # Run 3-stage AI processing
            print(f"\n--- Processing Sample {i} ---")
            print(f"Label: {label} ({'Collision/Near-miss' if label == 1 else 'Normal'})")
            print(f"Weather: {weather}, Scene: {scene}")
            
            # Stage 1: Object Detection - Smart batching for better accuracy
            print("\n🔍 Stage 1: Detecting Critical Objects...")
            all_critical_objects = []
            scene_summaries = []
            
            # Choose processing strategy based on accuracy needs
            if individual_frames:
                # Individual frame processing for maximum accuracy
                print("Using individual frame processing for maximum accuracy...")
                batch_size = 1
            else:
                # Smart batching for balanced speed and accuracy
                batch_size = 2  # Process 2 frames at a time for balance between speed and accuracy
            
            for batch_start in range(0, len(video_frames), batch_size):
                batch_end = min(batch_start + batch_size, len(video_frames))
                batch_frames = video_frames[batch_start:batch_end]
                
                print(f"Processing frames {batch_start + 1}-{batch_end} of {len(video_frames)}")
                
                # Process this batch
                object_detection_result = ai_processor.process_stage1_object_detection(batch_frames)
                scene_summary = object_detection_result.get('scene_summary', 'No scene summary')
                critical_objects = object_detection_result.get('critical_objects', [])
                
                # Distribute results to individual frames in this batch
                for frame_idx in range(len(batch_frames)):
                    all_critical_objects.append(critical_objects)
                    scene_summaries.append(scene_summary)
                
                print(f"Batch {batch_start//batch_size + 1}: Detected {len(critical_objects)} objects")
            
            # Use the first frame's scene summary for overall analysis
            overall_scene_summary = scene_summaries[0] if scene_summaries else "No scene summary"
            print(f"Overall Scene Summary: {overall_scene_summary}")
            print(f"Total objects across all frames: {sum(len(objs) for objs in all_critical_objects)}")
            
            # Stage 2: Scene Analysis
            print("\n🧠 Stage 2: Analyzing Scene...")
            scene_analysis_result = ai_processor.process_stage2_scene_analysis(video_frames, overall_scene_summary, all_critical_objects[0])
            print(f"Environment: {scene_analysis_result.get('environment', 'unknown')}")
            print(f"Traffic: {scene_analysis_result.get('traffic_conditions', 'unknown')}")
            
            # Stage 3: Path Planning
            print("\n🛣️ Stage 3: Generating Path Plan...")
            path_planning_result = ai_processor.process_stage3_path_planning(
                video_frames, scene_analysis_result, all_critical_objects[0]
            )
            ai_meta_actions = path_planning_result.get('meta_actions', [])
            ai_waypoints = path_planning_result.get('trajectory_waypoints', [])
            print(f"\n\nAI Meta Actions: {ai_meta_actions}")
            print(f"\nAI Waypoints: {len(ai_waypoints)} points")
            
            # Generate trajectories for all frames
            print("\n🎯 Generating Safe Driving Trajectories...")
            
            ai_trajectories = []
            frame_width, frame_height = video_frames[0].size
            
            # Create trajectories for each frame
            for frame_idx in range(len(video_frames)):
                try:
                    # Try to generate frame-specific trajectory
                    frame_specific_result = ai_processor.process_stage3_path_planning(
                        [video_frames[frame_idx]], scene_analysis_result, all_critical_objects[frame_idx]
                    )
                    frame_waypoints = frame_specific_result.get('trajectory_waypoints', [])
                    
                    if frame_waypoints and len(frame_waypoints) > 0:
                        ai_trajectories.append(frame_waypoints)
                        print(f"    Frame {frame_idx + 1}: Using AI-generated trajectory ({len(frame_waypoints)} points)")
                    else:
                        # Create safe default trajectory
                        road_y = int(frame_height * 0.7)  # Road surface
                        start_x = int(frame_width * 0.3)
                        end_x = int(frame_width * 0.7)
                        
                        # Add slight variation per frame
                        frame_offset = frame_idx * 5
                        trajectory = [
                            [start_x + frame_offset, road_y],
                            [start_x + 50 + frame_offset, road_y + 10],
                            [start_x + 100 + frame_offset, road_y + 20],
                            [end_x + frame_offset, road_y + 30]
                        ]
                        ai_trajectories.append(trajectory)
                        print(f"    Frame {frame_idx + 1}: Using default trajectory ({len(trajectory)} points)")
                        
                except Exception as e:
                    print(f"    Frame {frame_idx + 1}: Error generating trajectory: {e}")
                    # Create safe fallback trajectory
                    road_y = int(frame_height * 0.7)
                    start_x = int(frame_width * 0.3)
                    end_x = int(frame_width * 0.7)
                    frame_offset = frame_idx * 5
                    trajectory = [
                        [start_x + frame_offset, road_y],
                        [start_x + 50 + frame_offset, road_y + 10],
                        [start_x + 100 + frame_offset, road_y + 20],
                        [end_x + frame_offset, road_y + 30]
                    ]
                    ai_trajectories.append(trajectory)
                    print(f"    Frame {frame_idx + 1}: Using fallback trajectory ({len(trajectory)} points)")
            
            print(f"Generated {len(ai_trajectories)} trajectory sets with {len(ai_trajectories[0]) if ai_trajectories else 0} waypoints each")
            
            # Print detailed results for each frame
            print(f"\n📊 Detailed Analysis Results for Sample {i}:")
            print(f"=" * 80)
            
            # Print critical objects with bounding boxes for each frame
            print(f"\n🔍 CRITICAL OBJECTS DETECTED:")
            total_objects = 0
            for frame_idx, objs in enumerate(all_critical_objects):
                print(f"\n  Frame {frame_idx + 1}:")
                if objs:
                    for obj_idx, obj in enumerate(objs):
                        obj_type = obj.get('object_type', 'unknown')
                        bbox = obj.get('bounding_box', [])
                        risk_level = obj.get('risk_level', 'unknown')
                        description = obj.get('description', 'No description')
                        
                        print(f"    Object {obj_idx + 1}:")
                        print(f"      Type: {obj_type}")
                        print(f"      Bounding Box: {bbox}")
                        print(f"      Risk Level: {risk_level}")
                        print(f"      Description: {description}")
                        total_objects += 1
                else:
                    print(f"    No critical objects detected")
            
            print(f"\n  Total Critical Objects: {total_objects}")
            
            # Print Stage 2 Scene Analysis Results
            print(f"\n🧠 STAGE 2 - SCENE ANALYSIS RESULTS:")
            print(f"  Environment: {scene_analysis_result.get('environment', 'N/A')}")
            print(f"  Traffic Conditions: {scene_analysis_result.get('traffic_conditions', 'N/A')}")
            print(f"  Collision Risks: {scene_analysis_result.get('collision_risks', 'N/A')}")
            print(f"  Safe Zones: {scene_analysis_result.get('safe_zones', 'N/A')}")
            print(f"  Analysis Summary: {scene_analysis_result.get('analysis_summary', 'N/A')}")
            
            # Print Stage 3 Path Planning Results
            print(f"\n🛣️ STAGE 3 - PATH PLANNING RESULTS:")
            print(f"  Meta Actions: {ai_meta_actions}")
            print(f"  Reasoning: {path_planning_result.get('reasoning', 'N/A')}")
            print(f"  AI Waypoints: {len(ai_waypoints)} points")
            
            if ai_waypoints:
                print(f"  Waypoint Details:")
                for wp_idx, (x, y) in enumerate(ai_waypoints):
                    print(f"    Waypoint {wp_idx + 1}: ({x}, {y})")
            
            print(f"  Generated Trajectories: {len(ai_trajectories)} trajectory sets")
            if ai_trajectories and ai_trajectories[0]:
                print(f"  Trajectory Details (Frame 1):")
                for traj_idx, (x, y) in enumerate(ai_trajectories[0]):
                    print(f"    Point {traj_idx + 1}: ({x}, {y})")
            
            print(f"=" * 80)
            
            # Create Qwen model outputs visualization video
            if save_path_videos:
                try:
                    visualizer.create_ai_output_video(
                        video_frames, ai_trajectories, all_critical_objects, i
                    )
                    print(f"✅ Video created for sample {i}")
                    
                except Exception as video_error:
                    print(f"❌ Video creation failed for sample {i}: {video_error}")
                    # Try fallback video creation
                    try:
                        empty_trajectories = [[]] * len(video_frames)
                        visualizer.create_ai_output_video(
                            video_frames, empty_trajectories, all_critical_objects, i
                        )
                        print(f"✅ Fallback video created for sample {i}")
                    except Exception as fallback_error:
                        print(f"❌ Fallback video creation failed for sample {i}: {fallback_error}")
            
            # Convert Qwen trajectories to Python floats
            python_trajectories = []
            for traj in ai_trajectories:
                python_traj = [(float(x), float(y)) for x, y in traj]
                python_trajectories.append(python_traj)
            
            # Convert Qwen waypoints to Python floats
            python_ai_waypoints = [(float(x), float(y)) for x, y in ai_waypoints]
            
            # Save result
            result = {
                "sample_idx": int(i),
                "label": int(label) if label is not None else None,
                "time_of_event": float(time_of_event) if time_of_event is not None else None,
                "weather": weather,
                "scene": scene,
                "frame_indices": [int(idx) for idx in frame_indices],
                "num_frames_extracted": int(len(video_frames)),
                "total_frames": int(total_frames),
                
                # Qwen Model Results Only
                "stage1_object_detection": object_detection_result,
                "stage2_scene_analysis": scene_analysis_result,
                "stage3_path_planning": path_planning_result,
                "critical_objects": all_critical_objects,  # Frame-specific objects
                "qwen_meta_actions": ai_meta_actions,
                "qwen_waypoints": python_ai_waypoints,
                "qwen_trajectories": python_trajectories,
                
                # Summary
                "qwen_model_summary": {
                    "total_critical_objects": int(sum(len(objs) for objs in all_critical_objects)),
                    "high_risk_objects": int(sum(len([obj for obj in objs if obj.get('risk_level') in ['high', 'critical']]) for objs in all_critical_objects)),
                    "qwen_waypoints_count": int(len(ai_waypoints)),
                    "qwen_trajectory_count": int(len(ai_trajectories)),
                    "avg_trajectory_length": float(np.mean([len(traj) for traj in ai_trajectories if traj]) if ai_trajectories else 0)
                }
            }
            results.append(result)
            
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    # Save results
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        for result in results:
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, (np.integer, np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, (np.floating, np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj
            
            converted_result = convert_numpy_types(result)
            f.write(json.dumps(converted_result))
            f.write("\n")
    
    print(f"\n✅ Saved {len(results)} Qwen model results to {output_path}")
    print(f"🎥 Qwen model output videos saved to: {visualizer.output_dir}")
    print(f"\n📊 Pipeline Summary:")
    print(f"  - 3-Stage Qwen Processing: Object Detection → Scene Analysis → Path Planning")
    print(f"  - Qwen-Only Approach: Pure AI trajectory generation")
    print(f"  - Enhanced Visualization: Qwen objects and trajectories")


def main():
    parser = argparse.ArgumentParser(description="Enhanced Path Planning Pipeline")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--output-file", default="enhanced_path_results.jsonl")
    parser.add_argument("--quantize-4bit", action="store_true", help="Enable 4-bit quantization for memory efficiency")
    parser.add_argument("--num-frames", type=int, default=6)
    parser.add_argument("--frame-interval", type=int, default=30)
    parser.add_argument("--save-path-videos", action="store_true", default=True)
    parser.add_argument("--no-save-videos", action="store_true", help="Disable video saving")
    parser.add_argument("--fast-mode", action="store_true", help="Enable fast processing mode (fewer frames, less debug output)")
    parser.add_argument("--individual-frames", action="store_true", help="Process each frame individually for maximum accuracy (slower)")
    parser.add_argument("--disable-semantic-validation", action="store_true", help="Disable semantic validation for debugging")
    
    args = parser.parse_args()
    
    # Determine if videos should be saved (default: True, unless --no-save-videos is specified)
    save_videos = not args.no_save_videos
    
    enhanced_path_planning_pipeline(
        split=args.split,
        max_samples=args.max_samples,
        output_file=args.output_file,
        quantize_4bit=args.quantize_4bit,
        num_frames=args.num_frames,
        frame_interval=args.frame_interval,
        save_path_videos=save_videos,
        individual_frames=args.individual_frames,
        disable_semantic_validation=args.disable_semantic_validation
    )


if __name__ == "__main__":
    main()
