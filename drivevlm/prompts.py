from typing import List, Dict

ACTION_TOKENS = [
    "Speed up",
    "Slow down",
    "Speed up rapidly",
    "Slow down rapidly",
    "Go straight slowly",
    "Go straight at a constant speed",
    "Turn left",
    "Turn right",
    "Change lane to the left",
    "Change lane to the right",
    "Shift slightly to the left",
    "Shift slightly to the right",
    "Stop",
    "Wait",
    "Turn around",
    "Reverse",
]


def build_unified_prompt() -> str:
    return (
        "You are DriveVLM. Given a sequence of front-facing driving images from a dashcam video, output ONLY a single JSON object. No code fences.\n"
        "Analyze the temporal sequence to understand the driving scenario and potential collision risks.\n"
        "Keys: scene_description, scene_analysis, planning.\n"
        "scene_description: describe the scene evolution over time and list critical objects with brief reasons.\n"
        "scene_analysis: analyze how these objects influence the ego vehicle and identify collision risks or hazards.\n"
        "planning: {\"meta_actions\": [...], \"decisions\": \"...\"}.\n"
        "Allowed action tokens: "
        + ", ".join(ACTION_TOKENS)
        + "\n" 
        "Return format: {\"scene_description\": { ... }, \"scene_analysis\": { ... }, \"planning\": {\"meta_actions\": [...], \"decisions\": \"...\"}}"
    )


def build_object_detection_prompt(frame_width: int = 1280, frame_height: int = 720) -> str:
    """Stage 1: Simplified critical object detection with bounding boxes"""
    return (
        f"You are DriveVLM Object Detection Module. Given driving images ({frame_width}x{frame_height} pixels), identify at most 3 critical objects and provide their bounding boxes.\n"
        "IMPORTANT: Output ONLY a single JSON object. Do NOT use code fences (```json). Do NOT include any text before or after the JSON.\n"
        "For each critical object, provide:\n"
        "- object_type: type of object (vehicle, pedestrian, traffic_light, sign, obstacle)\n"
        f"- bounding_box: [x1, y1, x2, y2] coordinates in pixels (x: 0-{frame_width-1}, y: 0-{frame_height-1})\n"
        "- risk_level: potential risk (low, medium, high, critical)\n"
        "- description: brief description of the object\n"
        "\n"
        f"COORDINATE SYSTEM: Image is {frame_width}x{frame_height} pixels. Origin (0,0) is top-left. X increases rightward, Y increases downward.\n"
        f"Road area is typically in the lower portion of the image (y > {frame_height//2}).\n"
        "\n"
        "Return format: {\"scene_summary\": \"brief scene description\", \"critical_objects\": [{\"object_type\": \"...\", \"bounding_box\": [x1, y1, x2, y2], \"risk_level\": \"...\", \"description\": \"...\"}]}\n"
        f"Example: {{\"scene_summary\": \"Urban street with moderate traffic\", \"critical_objects\": [{{\"object_type\": \"vehicle\", \"bounding_box\": [100, 400, 300, 600], \"risk_level\": \"medium\", \"description\": \"White sedan ahead\"}}]}}"
    )


def build_scene_analysis_prompt(scene_summary: str, critical_objects: List[Dict]) -> str:
    """Stage 2: Scene analysis using scene summary and critical objects"""
    objects_info = ""
    if critical_objects:
        for i, obj in enumerate(critical_objects):
            objects_info += f"Object {i+1}: {obj.get('object_type', 'unknown')} at {obj.get('bounding_box', 'unknown')} ({obj.get('risk_level', 'unknown')} risk) - {obj.get('description', 'no description')}\n"
    
    return (
        f"You are DriveVLM Scene Analysis Module. Analyze the driving scenario:\n"
        f"\nScene Summary: {scene_summary}\n"
        f"\nCritical Objects:\n{objects_info}\n"
        f"Analyze:\n"
        f"1. Overall driving environment and road conditions\n"
        f"2. Traffic flow and density\n"
        f"3. Potential collision risks\n"
        f"4. Safe driving zones\n"
        f"\nIMPORTANT: Output ONLY a single JSON object. Do NOT use code fences (```json). Do NOT include any text before or after the JSON.\n"
        f"Return format: {{\"environment\": \"...\", \"traffic_conditions\": \"...\", \"collision_risks\": \"...\", \"safe_zones\": \"...\", \"analysis_summary\": \"...\"}}\n"
        f"Example: {{\"environment\": \"Urban street with good visibility\", \"traffic_conditions\": \"Moderate traffic flow\", \"collision_risks\": \"Low risk due to clear visibility\", \"safe_zones\": \"Maintain safe following distance\", \"analysis_summary\": \"Safe driving conditions\"}}"
    )


def build_path_planning_prompt(scene_analysis: Dict, critical_objects: List[Dict], frame_width: int = 1280, frame_height: int = 720) -> str:
    """Stage 3: Path planning with meta actions and trajectory waypoints"""
    scene_info = f"Environment: {scene_analysis.get('environment', 'unknown')}\n"
    scene_info += f"Traffic: {scene_analysis.get('traffic_conditions', 'unknown')}\n"
    scene_info += f"Risks: {scene_analysis.get('collision_risks', 'unknown')}\n"
    scene_info += f"Safe zones: {scene_analysis.get('safe_zones', 'unknown')}\n"
    
    objects_info = ""
    if critical_objects:
        for obj in critical_objects:
            if obj.get('risk_level') in ['high', 'critical']:
                objects_info += f"- {obj.get('object_type', 'unknown')} at {obj.get('bounding_box', 'unknown')} ({obj.get('risk_level', 'unknown')} risk)\n"
    
    return (
        f"You are DriveVLM Path Planning Module. Generate a safe driving plan for {frame_width}x{frame_height} pixel images:\n"
        f"\nScene Analysis:\n{scene_info}\n"
        f"High-Risk Objects:\n{objects_info}\n"
        f"Generate:\n"
        f"1. Meta-actions: sequence of high-level driving actions\n"
        f"2. Trajectory waypoints: specific coordinate points for the planned path\n"
        f"\nCOORDINATE SYSTEM: Image is {frame_width}x{frame_height} pixels. Origin (0,0) is TOP-LEFT corner.\n"
        f"- X increases RIGHTWARD (0 to {frame_width-1})\n"
        f"- Y increases DOWNWARD (0 to {frame_height-1})\n"
        f"- Road surface is in the LOWER portion: y > {frame_height//2} (around y > {frame_height//2})\n"
        f"- Sky/buildings are in the UPPER portion: y < {frame_height//2}\n"
        f"- Trajectory waypoints MUST be on the road surface (y > {frame_height//2}) to be realistic\n"
        f"\nAllowed action tokens: {', '.join(ACTION_TOKENS)}\n"
        f"\nIMPORTANT: Output ONLY a single JSON object. Do NOT use code fences (```json). Do NOT include any text before or after the JSON.\n"
        f"Return format: {{\"meta_actions\": [...], \"trajectory_waypoints\": [[x1, y1], [x2, y2], ...], \"reasoning\": \"...\"}}\n"
        f"Example: {{\"meta_actions\": [\"Go straight at a constant speed\", \"Turn left\"], \"trajectory_waypoints\": [[640, 500], [650, 520], [660, 540]], \"reasoning\": \"Safe path avoiding obstacles\"}}"
    )