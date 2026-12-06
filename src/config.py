from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class AppConfig:
    camera_index: int = 0
    camera_mjpg: bool = True
    camera_fps: float = 30.0
    frame_width: int = 1280
    frame_height: int = 720
    target_render_fps: float = 30.0
    max_faces: int = 2
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    smoothing_alpha: float = 0.35
    emotion_backend: str = "emotiefflib"
    emotion_emotiefflib_engine: str = "onnx"
    emotion_emotiefflib_model_name: str = "enet_b2_7"
    emotion_inference_interval_ms: int = 140
    emotion_min_face_width: int = 88
    emotion_crop_padding_ratio: float = 0.16
    emotion_crop_top_bias_ratio: float = 0.10
    emotion_context_padding_ratio: float = 0.28
    emotion_context_top_bias_ratio: float = 0.14
    emotion_model_base_weight: float = 0.66
    emotion_model_min_weight: float = 0.42
    emotion_model_max_weight: float = 0.82
    emotion_stability_max_motion: float = 0.11
    emotion_stability_max_yaw_ratio: float = 0.20
    emotion_stability_max_roll_degrees: float = 14.0
    emotion_label_threshold: float = 0.30
    emotion_label_hold_threshold: float = 0.24
    emotion_label_switch_margin: float = 0.08
    emotion_label_switch_frames: int = 2
    mirror_preview: bool = True
    draw_landmarks: bool = True
    show_labels: bool = True
    show_header: bool = False
    window_name: str = "AI Yüz Tanıma Prototype"
    model_path: str = str(PROJECT_ROOT / "models" / "face_landmarker.task")
    age_enabled: bool = True
    age_backend: str = "mivolo"
    age_mivolo_model_id: str = "iitolstykh/mivolo_v2"
    age_mivolo_cache_dir: str = str(PROJECT_ROOT / "models" / "mivolo_v2")
    age_mivolo_device: str = "auto"
    age_model_precision: str = "FP16"
    age_model_path: str = str(
        PROJECT_ROOT
        / "models"
        / "age-gender-recognition-retail-0013"
        / "FP16"
        / "age-gender-recognition-retail-0013.xml"
    )
    # Age: every usable frame counts with a quality weight (see src/age_aggregator.py).
    age_inference_interval_ms: int = 120
    age_locked_refresh_ms: int = 1000
    age_min_face_width: int = 64
    age_good_face_width: int = 150
    age_gate_max_yaw_ratio: float = 0.35
    age_gate_max_roll_degrees: float = 30.0
    age_flip_tta: bool = True
    age_window: int = 12
    age_change_years: float = 2.0
    age_lock_samples: int = 6
    age_lock_weight: float = 3.0
    age_lock_ms: int = 1500
    age_crop_padding_ratio: float = 0.18
    age_crop_top_bias_ratio: float = 0.08
    age_context_padding_ratio: float = 0.32
    age_context_top_bias_ratio: float = 0.18
    age_aligned_crop_size: int = 224
    age_body_width_scale: float = 3.4
    age_body_above_face_scale: float = 1.15
    age_body_below_face_scale: float = 4.8
    age_bias_years: float = 0.0
    gray_hair_bonus_max_years: float = 0.0
    # ── Duo challenge ───────────────────────────────────
    duo_smile_threshold: float = 0.50
    duo_smile_hold_seconds: float = 2.0
    duo_detection_seconds: float = 5.0
    duo_intro_seconds: float = 5.0
    duo_countdown_seconds: float = 5.0
    duo_task_seconds: float = 5.0
    duo_result_seconds: float = 10.0
    duo_cooldown_seconds: float = 15.0
    # ── Kids challenge (Sevimli Hayvanlar) ────────────────
    kids_max_age: int = 12
    kids_invite_delay_seconds: float = 6.0
    kids_smile_threshold: float = 0.45
    kids_smile_hold_seconds: float = 2.0
    kids_countdown_seconds: float = 4.0
    kids_task_seconds: float = 6.0
    kids_result_seconds: float = 10.0
    kids_cooldown_seconds: float = 20.0


DEFAULT_CONFIG = AppConfig()
