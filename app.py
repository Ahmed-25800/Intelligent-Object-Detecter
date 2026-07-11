"""
Real-Time Teachable Machine Image Classifier (TFLite version)
---------------------------------------------------------------
This avoids the Keras 3 H5 legacy-loader bug entirely by using a
TensorFlow Lite model instead of the .h5 file. TFLite is a flatbuffer
format with no Python class graph to reconstruct, so there is no
"groups" kwarg issue and no Sequential/Functional structural bug.

Requires: model_unquant.tflite + labels.txt exported from Teachable
Machine using Export Model -> Tensorflow Lite -> Floating point.
"""

import os
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "model.tflite"
LABELS_PATH = "labels.txt"
CAM_INDEX = 0
CONFIDENCE_THRESHOLD = 70.0  # only show a prediction above this % confidence


def load_labels(path):
    labels = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            labels.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    return labels


def load_interpreter(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

def preprocess_frame(frame, height, width, input_dtype):
    # Ensure color conversion happens cleanly from BGR to RGB
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Resize to the standard 224x224 shape expected by the model
    img_resized = cv2.resize(rgb_img, (width, height), interpolation=cv2.INTER_AREA)
    
    # Convert to floating point array and normalize
    img_array = np.asarray(img_resized, dtype=np.float32)
    normalized = (img_array / 127.5) - 1.0
    
    # Expand dimensions to create the batch shape (1, 224, 224, 3)
    normalized = np.expand_dims(normalized, axis=0)
    
    return normalized.astype(np.float32)


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Could not find '{MODEL_PATH}' in the current folder.")
    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"Could not find '{LABELS_PATH}' in the current folder.")

    labels = load_labels(LABELS_PATH)
    interpreter = load_interpreter(MODEL_PATH)

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    _, in_height, in_width, _ = input_details["shape"]
    input_dtype = input_details["dtype"]

    print(f"Model expects input shape: {input_details['shape']}, dtype: {input_dtype}")

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAM_INDEX}.")

    # --- ADD THESE FORCES TO FIX THE CORRUPTED VIDEO FEED ---
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # --------------------------------------------------------

    print("Starting live inference. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam.")
                break

            input_tensor = preprocess_frame(frame, in_height, in_width, input_dtype)

            interpreter.set_tensor(input_details["index"], input_tensor)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details["index"])[0]

            top_idx = int(np.argmax(predictions))
            class_name = labels[top_idx] if top_idx < len(labels) else f"Class {top_idx}"
            confidence = float(predictions[top_idx]) * 100.0

            if confidence >= CONFIDENCE_THRESHOLD:
                overlay_text = f"{class_name}: {confidence:.1f}%"
                overlay_color = (0, 255, 0)  # green = confident
            else:
                overlay_text = f"No confident match ({confidence:.1f}%)"
                overlay_color = (0, 165, 255)  # orange = uncertain
            cv2.putText(
                frame,
                overlay_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                overlay_color,
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Teachable Machine - Live Classification (TFLite)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Quit key pressed. Shutting down.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()