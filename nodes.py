"""
ComfyUI Custom Nodes: AWS Rekognition Suite
  - AWSRekognitionFaceCompare  : single image face comparison
  - RekogniFlowBatch        : batch comparison with threshold retry
  - AWSFaceQualityBatch        : batch quality scoring (sharpness/brightness/pose)
  - FaceSimilarityDisplay      : score formatter helper
"""

import io
import json
import os
import traceback
from pathlib import Path

import boto3
import numpy as np
import torch
from PIL import Image
from botocore.exceptions import BotoCoreError, ClientError


# ═══════════════════════════════════════════════════════════════════════════════
#  .ENV LOADER
#  Looks for a .env file in the same folder as this nodes.py file.
#  Values found there are injected into os.environ so boto3 picks them up
#  automatically — the node fields can be left blank.
# ═══════════════════════════════════════════════════════════════════════════════

def _load_dotenv() -> None:
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return

    loaded = []
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            # skip blank lines and comments
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key   = key.strip()
            value = value.strip()
            # strip optional surrounding quotes: "value" or 'value'
            if len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]:
                value = value[1:-1]
            # only set if not already defined in the real environment
            if key and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)

    if loaded:
        print(f"[RekogniFlow] Loaded from .env: {', '.join(loaded)}")
    else:
        print("[RekogniFlow] .env found but no new variables loaded (already set in environment)")


_load_dotenv()   # runs once when ComfyUI imports this module


# ═══════════════════════════════════════════════════════════════════════════════
#  SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

AWS_MAX_BYTES = 5_000_000
AWS_MAX_DIM   = 4096


def tensor_to_pil(tensor: torch.Tensor, index: int = 0) -> Image.Image:
    """Convert one image from a ComfyUI batch tensor (B,H,W,C) to PIL."""
    img = tensor[index].cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def batch_size(tensor: torch.Tensor) -> int:
    return tensor.shape[0]


def pil_to_bytes_under_limit(pil_img: Image.Image, initial_quality: int = 95) -> bytes:
    """
    Encode PIL image to JPEG bytes guaranteed under AWS 5 MB limit.
    Automatically reduces quality then resolution until it fits.
    """
    img = pil_img.copy()

    # Cap pixel dimensions at AWS max
    w, h = img.size
    if max(w, h) > AWS_MAX_DIM:
        scale = AWS_MAX_DIM / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        print(f"[RekogniFlow] Resized {w}x{h} -> {img.size[0]}x{img.size[1]}")

    quality_steps = sorted(set([initial_quality, 90, 80, 70, 60, 50]), reverse=True)

    while True:
        for q in quality_steps:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q, subsampling=0)
            data = buf.getvalue()
            if len(data) <= AWS_MAX_BYTES:
                print(f"[RekogniFlow] Encoded {img.size[0]}x{img.size[1]} q={q} -> {len(data)//1024} KB")
                return data
        w, h = img.size
        if max(w, h) <= 128:
            print("[RekogniFlow] Warning: cannot reduce below 5 MB, sending anyway")
            return data
        img = img.resize((w // 2, h // 2), Image.LANCZOS)
        print(f"[RekogniFlow] Halving resolution to {img.size[0]}x{img.size[1]}")


def make_client(aws_region: str, aws_access_key: str, aws_secret_key: str):
    """
    Build a boto3 Rekognition client.

    Credential priority (first wins):
      1. Values typed directly into the node fields
      2. .env file  (loaded into os.environ at startup)
      3. Real environment variables (AWS_ACCESS_KEY_ID etc.)
      4. ~/.aws/credentials file (standard AWS CLI profile)
    """
    region = aws_region.strip()     or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    key    = aws_access_key.strip() or os.environ.get("AWS_ACCESS_KEY_ID",     "")
    secret = aws_secret_key.strip() or os.environ.get("AWS_SECRET_ACCESS_KEY", "")

    if key and secret:
        print(f"[RekogniFlow] Using explicit credentials for region={region}")
        return boto3.client(
            "rekognition",
            region_name=region,
            aws_access_key_id=key,
            aws_secret_access_key=secret,
        )

    print(f"[RekogniFlow] Using boto3 default credential chain for region={region}")
    return boto3.client("rekognition", region_name=region)


def single_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Convert PIL back to a (1,H,W,C) ComfyUI tensor."""
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


# ═══════════════════════════════════════════════════════════════════════════════
#  NODE 1 — SINGLE IMAGE FACE COMPARE  (unchanged from v1)
# ═══════════════════════════════════════════════════════════════════════════════

class AWSRekognitionFaceCompare:
    """Compare one source face image against one target image."""

    CATEGORY = "RekogniFlow"
    FUNCTION = "compare_faces"
    RETURN_TYPES = ("FLOAT", "STRING")
    RETURN_NAMES = ("similarity_score", "detail_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_source":   ("IMAGE",),
                "image_target":   ("IMAGE",),
                "aws_region":     ("STRING", {"default": "us-east-1", "multiline": False}),
                "aws_access_key": ("STRING", {"default": "",          "multiline": False}),
                "aws_secret_key": ("STRING", {"default": "",          "multiline": False}),
            },
            "optional": {
                "face_match_threshold": ("FLOAT", {"default": 80.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "image_quality":        ("INT",   {"default": 95, "min": 50, "max": 100}),
            },
        }

    def compare_faces(self, image_source, image_target, aws_region,
                      aws_access_key, aws_secret_key,
                      face_match_threshold=80.0, image_quality=95):
        try:
            client    = make_client(aws_region, aws_access_key, aws_secret_key)
            src_bytes = pil_to_bytes_under_limit(tensor_to_pil(image_source), image_quality)
            tgt_bytes = pil_to_bytes_under_limit(tensor_to_pil(image_target), image_quality)

            resp         = client.compare_faces(
                SourceImage={"Bytes": src_bytes},
                TargetImage={"Bytes": tgt_bytes},
                SimilarityThreshold=face_match_threshold,
                QualityFilter="AUTO",
            )
            face_matches = resp.get("FaceMatches", [])
            unmatched    = resp.get("UnmatchedFaces", [])
            source_face  = resp.get("SourceImageFace", {})

            if face_matches:
                best       = max(face_matches, key=lambda m: m["Similarity"])
                similarity = float(best["Similarity"])
                detail     = {
                    "status": "MATCH",
                    "similarity": similarity,
                    "source_face_confidence":  source_face.get("Confidence"),
                    "matched_face_confidence": best["Face"].get("Confidence"),
                    "source_bounding_box":     source_face.get("BoundingBox"),
                    "target_bounding_box":     best["Face"].get("BoundingBox"),
                    "total_matches_found":     len(face_matches),
                    "total_unmatched_faces":   len(unmatched),
                }
            else:
                similarity = 0.0
                detail     = {
                    "status": "NO_MATCH",
                    "similarity": 0.0,
                    "total_unmatched_faces": len(unmatched),
                    "source_face_confidence": source_face.get("Confidence"),
                }

            print(f"[RekogniFlow.Compare] {similarity:.6f}% | {detail['status']}")
            return (similarity, json.dumps(detail, indent=2))

        except ClientError as e:
            code = e.response["Error"]["Code"]
            msg  = e.response["Error"]["Message"]
            print(f"[RekogniFlow.Compare] AWS Error {code}: {msg}")
            return (0.0, json.dumps({"status": "AWS_ERROR", "code": code, "message": msg}, indent=2))
        except Exception as e:
            print(f"[RekogniFlow.Compare] Error: {e}\n{traceback.format_exc()}")
            return (0.0, json.dumps({"status": "ERROR", "message": str(e)}, indent=2))


# ═══════════════════════════════════════════════════════════════════════════════
#  NODE 2 — BATCH FACE COMPARE  (new)
# ═══════════════════════════════════════════════════════════════════════════════

class RekogniFlowBatch:
    """
    Compare a batch of candidate images against a fixed reference face.
    Stops early the moment a score >= target_threshold is found.
    Returns the best image found (highest scorer), its score, and a full log.
    """

    CATEGORY = "image/face/aws"
    FUNCTION = "compare_batch"
    RETURN_TYPES = ("IMAGE", "FLOAT", "INT",    "STRING",         "STRING")
    RETURN_NAMES = ("best_image", "best_score", "attempts_used", "threshold_met", "detail_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_source":    ("IMAGE",),
                "image_batch":     ("IMAGE",),
                "aws_region":      ("STRING", {"default": "us-east-1", "multiline": False}),
                "aws_access_key":  ("STRING", {"default": "",          "multiline": False}),
                "aws_secret_key":  ("STRING", {"default": "",          "multiline": False}),
            },
            "optional": {
                "target_threshold": ("FLOAT", {"default": 95.0, "min": 0.0, "max": 100.0, "step": 0.1, "display": "slider"}),
                "max_retries":      ("INT",   {"default": 5,    "min": 1,   "max": 20}),
                "image_quality":    ("INT",   {"default": 95,   "min": 50,  "max": 100}),
            },
        }

    def compare_batch(self, image_source, image_batch, aws_region,
                      aws_access_key, aws_secret_key,
                      target_threshold=95.0, max_retries=5, image_quality=95):
        try:
            client    = make_client(aws_region, aws_access_key, aws_secret_key)
            n         = min(batch_size(image_batch), max_retries)
            src_bytes = pil_to_bytes_under_limit(tensor_to_pil(image_source), image_quality)

            print(f"[RekogniFlow.CompareBatch] Starting — {n} candidates, threshold={target_threshold}%")

            attempts     = []
            best_score   = -1.0
            best_index   = 0
            threshold_met = False

            for i in range(n):
                pil_tgt   = tensor_to_pil(image_batch, i)
                tgt_bytes = pil_to_bytes_under_limit(pil_tgt, image_quality)

                try:
                    resp = client.compare_faces(
                        SourceImage={"Bytes": src_bytes},
                        TargetImage={"Bytes": tgt_bytes},
                        SimilarityThreshold=0.0,   # always get a score
                        QualityFilter="AUTO",
                    )
                    face_matches = resp.get("FaceMatches", [])
                    source_face  = resp.get("SourceImageFace", {})

                    if face_matches:
                        score = float(max(face_matches, key=lambda m: m["Similarity"])["Similarity"])
                        status = "compared"
                    else:
                        score  = 0.0
                        status = "no_face_detected"

                except ClientError as e:
                    score  = 0.0
                    status = f"aws_error:{e.response['Error']['Code']}"

                attempt_log = {
                    "attempt":   i + 1,
                    "score":     round(score, 6),
                    "status":    status,
                    "passed":    score >= target_threshold,
                }
                attempts.append(attempt_log)

                marker = "✓ PASS" if score >= target_threshold else "✗ fail"
                print(f"[RekogniFlow.CompareBatch] Attempt {i+1}/{n}: {score:.6f}% {marker}")

                if score > best_score:
                    best_score = score
                    best_index = i

                if score >= target_threshold:
                    threshold_met = True
                    print(f"[RekogniFlow.CompareBatch] Threshold met on attempt {i+1} — stopping early")
                    break

            if not threshold_met:
                print(f"[RekogniFlow.CompareBatch] Threshold NOT met after {len(attempts)} attempts. "
                      f"Returning best: {best_score:.6f}% (attempt {best_index+1})")

            best_pil    = tensor_to_pil(image_batch, best_index)
            best_tensor = single_tensor(best_pil)

            summary = {
                "threshold_met":    threshold_met,
                "target_threshold": target_threshold,
                "best_score":       round(best_score, 6),
                "best_attempt":     best_index + 1,
                "attempts_used":    len(attempts),
                "total_in_batch":   n,
                "attempts":         attempts,
            }

            return (
                best_tensor,
                best_score,
                len(attempts),
                "YES" if threshold_met else "NO",
                json.dumps(summary, indent=2),
            )

        except Exception as e:
            print(f"[RekogniFlow.CompareBatch] Fatal error: {e}\n{traceback.format_exc()}")
            fallback = single_tensor(tensor_to_pil(image_batch, 0))
            return (fallback, 0.0, 0, "NO", json.dumps({"status": "ERROR", "message": str(e)}, indent=2))


# ═══════════════════════════════════════════════════════════════════════════════
#  NODE 3 — BATCH FACE QUALITY  (new)
# ═══════════════════════════════════════════════════════════════════════════════

class AWSFaceQualityBatch:
    """
    Score a batch of images for face technical quality using AWS Rekognition DetectFaces.

    Quality score (0-100) is a weighted composite:
      - Sharpness  (weight 35%) — how in-focus the face is
      - Brightness (weight 30%) — exposure quality
      - Pose score (weight 35%) — how front-facing (penalises high yaw/pitch/roll)

    Returns the image with the highest composite score.
    Optionally filters by minimum score threshold.
    """

    CATEGORY = "image/face/aws"
    FUNCTION = "quality_batch"
    RETURN_TYPES = ("IMAGE", "FLOAT", "INT",    "STRING",         "STRING")
    RETURN_NAMES = ("best_image", "best_score", "best_attempt", "threshold_met", "detail_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_batch":    ("IMAGE",),
                "aws_region":     ("STRING", {"default": "us-east-1", "multiline": False}),
                "aws_access_key": ("STRING", {"default": "",          "multiline": False}),
                "aws_secret_key": ("STRING", {"default": "",          "multiline": False}),
            },
            "optional": {
                "target_threshold": ("FLOAT", {"default": 80.0, "min": 0.0, "max": 100.0, "step": 0.1, "display": "slider"}),
                "max_images":       ("INT",   {"default": 5, "min": 1, "max": 20}),
                "image_quality":    ("INT",   {"default": 95, "min": 50, "max": 100}),
                # Scoring weights (must sum to 100 but node accepts any values — auto-normalised)
                "weight_sharpness":  ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "weight_brightness": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "weight_pose":       ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
            },
        }

    @staticmethod
    def _pose_score(yaw: float, pitch: float, roll: float) -> float:
        """
        Convert pose angles (degrees) into a 0-100 score.
        Perfect forward-facing (0,0,0) = 100.
        Each degree off-axis costs points; capped at 45° per axis = 0 points.
        """
        max_angle = 45.0
        yaw_s   = max(0.0, 1.0 - abs(yaw)   / max_angle)
        pitch_s = max(0.0, 1.0 - abs(pitch) / max_angle)
        roll_s  = max(0.0, 1.0 - abs(roll)  / max_angle)
        return ((yaw_s + pitch_s + roll_s) / 3.0) * 100.0

    @staticmethod
    def _composite(sharpness: float, brightness: float, pose: float,
                   w_sharp: float, w_bright: float, w_pose: float) -> float:
        total = w_sharp + w_bright + w_pose
        if total == 0:
            return 0.0
        return (sharpness * w_sharp + brightness * w_bright + pose * w_pose) / total

    def quality_batch(self, image_batch, aws_region, aws_access_key, aws_secret_key,
                      target_threshold=80.0, max_images=5, image_quality=95,
                      weight_sharpness=35.0, weight_brightness=30.0, weight_pose=35.0):
        try:
            client = make_client(aws_region, aws_access_key, aws_secret_key)
            n      = min(batch_size(image_batch), max_images)

            print(f"[RekogniFlow.QualityBatch] Scoring {n} images, threshold={target_threshold}%")

            results      = []
            best_score   = -1.0
            best_index   = 0
            threshold_met = False

            for i in range(n):
                pil_img  = tensor_to_pil(image_batch, i)
                img_bytes = pil_to_bytes_under_limit(pil_img, image_quality)

                try:
                    resp  = client.detect_faces(
                        Image={"Bytes": img_bytes},
                        Attributes=["ALL"],
                    )
                    faces = resp.get("FaceDetails", [])

                    if not faces:
                        entry = {
                            "attempt": i + 1,
                            "composite_score": 0.0,
                            "status": "no_face_detected",
                            "sharpness": None,
                            "brightness": None,
                            "pose_score": None,
                            "yaw": None, "pitch": None, "roll": None,
                            "passed": False,
                        }
                        results.append(entry)
                        print(f"[RekogniFlow.QualityBatch] Image {i+1}: no face detected")
                        continue

                    # Use the most confident face (largest bounding box if confidence tied)
                    face       = max(faces, key=lambda f: f.get("Confidence", 0))
                    quality    = face.get("Quality", {})
                    pose       = face.get("Pose",    {})
                    sharpness  = float(quality.get("Sharpness",  0))
                    brightness = float(quality.get("Brightness", 0))
                    yaw        = float(pose.get("Yaw",   0))
                    pitch      = float(pose.get("Pitch", 0))
                    roll       = float(pose.get("Roll",  0))
                    pose_sc    = self._pose_score(yaw, pitch, roll)
                    composite  = self._composite(sharpness, brightness, pose_sc,
                                                 weight_sharpness, weight_brightness, weight_pose)

                    passed = composite >= target_threshold
                    entry  = {
                        "attempt":         i + 1,
                        "composite_score": round(composite,  4),
                        "sharpness":       round(sharpness,  4),
                        "brightness":      round(brightness, 4),
                        "pose_score":      round(pose_sc,    4),
                        "yaw":             round(yaw,   2),
                        "pitch":           round(pitch, 2),
                        "roll":            round(roll,  2),
                        "face_confidence": round(float(face.get("Confidence", 0)), 4),
                        "status":          "scored",
                        "passed":          passed,
                    }
                    results.append(entry)

                    marker = "✓ PASS" if passed else "✗ fail"
                    print(f"[RekogniFlow.QualityBatch] Image {i+1}: composite={composite:.2f}% "
                          f"(sharp={sharpness:.1f} bright={brightness:.1f} pose={pose_sc:.1f}) {marker}")

                    if composite > best_score:
                        best_score = composite
                        best_index = i

                    if passed and not threshold_met:
                        threshold_met = True

                except ClientError as e:
                    code  = e.response["Error"]["Code"]
                    entry = {"attempt": i+1, "composite_score": 0.0,
                             "status": f"aws_error:{code}", "passed": False}
                    results.append(entry)
                    print(f"[RekogniFlow.QualityBatch] Image {i+1}: AWS error {code}")

            if best_score < 0:
                best_score = 0.0

            print(f"[RekogniFlow.QualityBatch] Done. Best: image {best_index+1} with score {best_score:.4f}%")

            best_pil    = tensor_to_pil(image_batch, best_index)
            best_tensor = single_tensor(best_pil)

            summary = {
                "threshold_met":    threshold_met,
                "target_threshold": target_threshold,
                "best_score":       round(best_score, 6),
                "best_attempt":     best_index + 1,
                "images_scored":    n,
                "weights": {
                    "sharpness":  weight_sharpness,
                    "brightness": weight_brightness,
                    "pose":       weight_pose,
                },
                "results": results,
            }

            return (
                best_tensor,
                best_score,
                best_index + 1,
                "YES" if threshold_met else "NO",
                json.dumps(summary, indent=2),
            )

        except Exception as e:
            print(f"[RekogniFlow.QualityBatch] Fatal error: {e}\n{traceback.format_exc()}")
            fallback = single_tensor(tensor_to_pil(image_batch, 0))
            return (fallback, 0.0, 1, "NO", json.dumps({"status": "ERROR", "message": str(e)}, indent=2))


# ═══════════════════════════════════════════════════════════════════════════════
#  NODE 4 — SCORE DISPLAY HELPER  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

class FaceSimilarityDisplay:
    """Formats a raw float score into a labelled percentage string."""

    CATEGORY = "image/face/aws"
    FUNCTION = "format_score"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("formatted_score",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "similarity_score": ("FLOAT", {"forceInput": True}),
                "decimal_places":   ("INT",   {"default": 4, "min": 0, "max": 10}),
            }
        }

    def format_score(self, similarity_score: float, decimal_places: int = 4):
        if   similarity_score >= 95: label = "EXCELLENT"
        elif similarity_score >= 80: label = "GOOD"
        elif similarity_score >= 50: label = "POSSIBLE"
        else:                        label = "NO MATCH"
        result = f"{similarity_score:.{decimal_places}f}% — {label}"
        print(f"[RekogniFlow.Display] {result}")
        return (result,)


# ═══════════════════════════════════════════════════════════════════════════════
#  REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════════

NODE_CLASS_MAPPINGS = {
    "RekogniFlow_FaceCompare":       AWSRekognitionFaceCompare,
    "RekogniFlow_FaceCompareBatch":  RekogniFlowBatch,
    "RekogniFlow_FaceQualityBatch":  AWSFaceQualityBatch,
    "RekogniFlow_ScoreDisplay":      FaceSimilarityDisplay,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RekogniFlow_FaceCompare":      "RekogniFlow 🔍 Face Compare",
    "RekogniFlow_FaceCompareBatch": "RekogniFlow 🔁 Face Compare (batch)",
    "RekogniFlow_FaceQualityBatch": "RekogniFlow ⭐ Face Quality (batch)",
    "RekogniFlow_ScoreDisplay":     "RekogniFlow 📊 Score Display",
}
