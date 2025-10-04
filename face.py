import cv2
import os
import numpy as np
import time
from insightface.app import FaceAnalysis

# Initialize Face Recognition Model
face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0)

# Paths
STORAGE_PATH = "stored_faces"
os.makedirs(STORAGE_PATH, exist_ok=True)

# Max images per unknown person before rename prompt
MAX_IMAGES_PER_PERSON = 20  

# Store known and unknown faces
known_faces = {}  
unknown_faces = {}  
captured_images = {}

# Load known faces from storage
def load_known_faces():
    global known_faces, captured_images
    for folder in os.listdir(STORAGE_PATH):
        folder_path = os.path.join(STORAGE_PATH, folder)
        if os.path.isdir(folder_path):
            captured_images[folder] = len(os.listdir(folder_path))
            for img_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_file)
                img = cv2.imread(img_path)
                if img is not None:
                    embedding = get_face_embedding(img)
                    if embedding is not None:
                        known_faces[folder] = embedding

# Extract face embedding
def get_face_embedding(face):
    try:
        faces = face_app.get(face)
        if faces:
            return faces[0].normed_embedding
    except Exception as e:
        print(f"Embedding error: {e}")
    return None

# Compare face embeddings
def recognize_face(face_embedding):
    best_match = "Unknown"
    best_similarity = 0.0

    # Check known faces first
    for name, encoding in known_faces.items():
        similarity = np.dot(face_embedding, encoding)
        if similarity > 0.6 and similarity > best_similarity:
            best_match = name
            best_similarity = similarity

    # If unknown, check among unknown faces
    if best_match == "Unknown":
        for unknown_id, encoding in unknown_faces.items():
            similarity = np.dot(face_embedding, encoding)
            if similarity > 0.6:
                return unknown_id, similarity

    return best_match, best_similarity

# Save face image in the correct folder
def save_face_image(face, person_name):
    """Ensures 20 images are stored correctly per person."""
    person_folder = os.path.join(STORAGE_PATH, person_name)
    os.makedirs(person_folder, exist_ok=True)

    # Count existing images dynamically
    img_count = len(os.listdir(person_folder))

    # Check if limit is reached
    if img_count >= MAX_IMAGES_PER_PERSON:
        return  

    # Save the image
    image_path = os.path.join(person_folder, f"image_{img_count + 1}.jpg")
    cv2.imwrite(image_path, face.copy())  # 🔹 Ensure the image is copied properly

    # Update the count correctly
    captured_images[person_name] = img_count + 1

    # If 20 images are captured, prompt for rename
    if captured_images[person_name] == MAX_IMAGES_PER_PERSON:
        new_name = input(f"Rename '{person_name}' to: ")
        if new_name:
            new_path = os.path.join(STORAGE_PATH, new_name)
            os.rename(person_folder, new_path)
            known_faces[new_name] = known_faces.pop(person_name)
            captured_images[new_name] = captured_images.pop(person_name)
            print(f"Renamed to {new_name}!")

# Blur background when multiple faces are detected
def blur_background(frame, faces):
    mask = np.zeros_like(frame)
    for face in faces:
        x, y, w, h = face.bbox.astype(int)
        mask[y:y+h, x:x+w] = frame[y:y+h, x:x+w]

    blurred_frame = cv2.GaussianBlur(frame, (55, 55), 30)
    return np.where(mask != 0, mask, blurred_frame)

# Main function
def main():
    global known_faces, unknown_faces
    load_known_faces()

    cap = cv2.VideoCapture(0)
    fps_start_time = time.time()
    frame_count = 0
    unknown_id_counter = 1  

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = face_app.get(frame)
        frame_count += 1

        if len(faces) > 1:
            frame = blur_background(frame, faces)

        for face in faces:
            x, y, width, height = face.bbox.astype(int)
            confidence = face.det_score * 100  
            face_image = frame[y:y+height, x:x+width].copy()

            try:
                face_embedding = face.normed_embedding
                if face_embedding is None:
                    continue

                name, similarity = recognize_face(face_embedding)

                if name == "Unknown":
                    # Assign a consistent ID to unknown person
                    person_name = None
                    for unknown_id, encoding in unknown_faces.items():
                        if np.dot(face_embedding, encoding) > 0.6:  # Re-identify
                            person_name = unknown_id
                            break

                    if person_name is None:  # New unknown person
                        person_name = f"Person_{unknown_id_counter}"
                        unknown_faces[person_name] = face_embedding
                        unknown_id_counter += 1

                    # 🔹 Ensure 20 images are stored properly
                    if captured_images.get(person_name, 0) < MAX_IMAGES_PER_PERSON:
                        save_face_image(face_image, person_name)

                    color = (0, 0, 255)  # Red for unknown
                else:
                    color = (0, 255, 0)  # Green for known

                # 🔹 Draw bounding box correctly on the face
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                text = f"{name} ({similarity*100:.2f}%)"
                cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            except Exception as e:
                print(f"Error processing face: {e}")

        # Calculate FPS
        fps_end_time = time.time()
        time_diff = fps_end_time - fps_start_time
        if time_diff > 0:
            fps = frame_count / time_diff
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
