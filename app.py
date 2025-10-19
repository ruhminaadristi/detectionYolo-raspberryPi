import cv2
from ultralytics import YOLO, solutions
import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import time
import numpy as np
import json
import os
import logging
from typing import Dict, List, Tuple, Optional, Any

# Pengaturan logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ParkingDetectionSystem:
    #Inisialisasi sistem deteksi parkir
    def __init__(self, firebase_credentials_path: str = 'tugasakhir-2a01a-firebase-adminsdk-fbsvc-4d66a56687.json'):
        self.firebase_credentials_path = firebase_credentials_path
        self.object_labels = {2: "Car", 3: "Motorcycle"}
        self.model = None
        self.camera = None
        self.parking_areas = [] # bounding box area parkir
        self.parking_status = {} # status slot parkir
        self.object_history = {}
        
        # Konfigurasi RTSP Ip Camera
        self.rtsp_config = {
            'url': 'rtsp://tugasAkhir:godhonggedhang@192.168.47.65:554/stream1',
            'buffer_size': 1,
            'fps': 30,
            'width': 1920,
            'height': 1080,
            'codec': 'MJPG'
        }
        
        # Parameter deteksi objek kendaraan
        self.detection_params = {
            'conf_threshold': 0.25,
            'iou_threshold': 0.45,
            'imgsz': 640,
            'classes': [2, 3]  # Hanya mobil dan motor
        }
        
        # Parameter pelacakan objek
        self.tracking_params = {
            'consistent_frames_required': 3,
            'max_history_size': 100
        }
        
        self._initialize_firebase()
        self._load_yolo_model()
    
    #Inisialisasi koneksi Firebase Realtime Database
    def _initialize_firebase(self) -> bool:
        try:
            if not firebase_admin._apps:
                cred = credentials.Certificate(self.firebase_credentials_path)
                firebase_admin.initialize_app(cred, {
                    'databaseURL': 'https://tugasakhir-2a01a-default-rtdb.asia-southeast1.firebasedatabase.app'
                })
            logger.info("Firebase initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Firebase initialization failed: {e}")
            return False
    
    #Memuat model YOLO
    def _load_yolo_model(self) -> bool:
        try:
            self.model = YOLO('yolov8n.pt')
            logger.info("YOLO model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            return False
    
    #Pengaturan koneksi kamera dengan mekanisme retry
    def setup_camera(self) -> Optional[cv2.VideoCapture]:
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                logger.info(f"Attempting to connect to camera (attempt {attempt + 1}/{max_retries})")
                
                camera = cv2.VideoCapture(self.rtsp_config['url'])
                
                # Konfigurasi properti kamera
                camera.set(cv2.CAP_PROP_BUFFERSIZE, self.rtsp_config['buffer_size'])
                camera.set(cv2.CAP_PROP_FPS, self.rtsp_config['fps'])
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.rtsp_config['width'])
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.rtsp_config['height'])
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.rtsp_config['codec']))
                
                # Tes koneksi
                if not camera.isOpened():
                    raise ConnectionError("Cannot open camera stream")
                
                ret, frame = camera.read()
                if not ret or frame is None:
                    raise ConnectionError("Cannot read frame from camera")
                
                logger.info("Camera connected successfully")
                return camera
                
            except Exception as e:
                logger.warning(f"Camera connection attempt {attempt + 1} failed: {e}")
                if camera:
                    camera.release()
                
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
        
        logger.error("Failed to connect to camera after all attempts")
        return None
    
    #Membuat bounding box area parkir
    def create_bounding_boxes(self) -> bool:
        try:
            logger.info("Starting bounding box creation...")
            
            camera = self.setup_camera()
            if camera is None:
                return False
            
            ret, first_frame = camera.read()
            if not ret:
                logger.error("Cannot capture first frame")
                camera.release()
                return False
            
            # Simpan frame referensi
            cv2.imwrite('reference_frame.jpg', first_frame)
            cv2.imwrite('first_frame.jpg', first_frame)
            
            # Buat pemilih area parkir
            parking_selector = solutions.ParkingPtsSelection()
            parking_points = parking_selector(source='first_frame.jpg')
            
            if parking_points and len(parking_points) > 0:
                # Persiapkan data untuk disimpan
                json_data = []
                for points in parking_points:
                    json_data.append({"points": points.tolist()})
                
                # Tambahkan informasi resolusi
                json_data.append({
                    "original_resolution": {
                        "width": int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    }
                })
                
                # Simpan ke file
                with open('bounding_boxes.json', 'w') as f:
                    json.dump(json_data, f, indent=2)
                
                logger.info(f"Successfully created {len(parking_points)} bounding boxes")
                camera.release()
                cv2.destroyAllWindows()
                return True
            else:
                logger.warning("No parking points created")
                camera.release()
                return False
                
        except Exception as e:
            logger.error(f"Error creating bounding boxes: {e}")
            return False
    
    #Memuat area parkir dari file JSON
    def load_parking_areas(self, camera_width: int, camera_height: int) -> bool:
        try:
            if not os.path.exists('bounding_boxes.json'):
                logger.warning("Bounding boxes file not found")
                return False
            
            with open('bounding_boxes.json', 'r') as f:
                parking_data = json.load(f)
            
            self.parking_areas = []
            original_width = camera_width
            original_height = camera_height
            
            # Ekstrak resolusi dan area parkir
            for item in parking_data:
                if isinstance(item, dict):
                    if "original_resolution" in item:
                        original_width = item["original_resolution"]["width"]
                        original_height = item["original_resolution"]["height"]
                    elif "points" in item:
                        points = np.array(item["points"], dtype=np.float32)
                        
                        # Skala koordinat jika resolusi berbeda
                        if original_width != camera_width or original_height != camera_height:
                            points[:, 0] = points[:, 0] * camera_width / original_width
                            points[:, 1] = points[:, 1] * camera_height / original_height
                        
                        self.parking_areas.append(points)
            
            # Inisialisasi status parkir
            self.parking_status = {i: False for i in range(len(self.parking_areas))}
            
            logger.info(f"Loaded {len(self.parking_areas)} parking areas")
            logger.info(f"Resolution scaling: {original_width}x{original_height} -> {camera_width}x{camera_height}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading parking areas: {e}")
            return False

    # Membuat mask area parkir untuk pengecekan area
    def create_parking_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        for i, area in enumerate(self.parking_areas):
            cv2.fillPoly(mask, [area.astype(np.int32)], i + 1)
        return mask
    
    #Memproses hasil deteksi YOLO
    def process_detections(self, results: Any, parking_mask: np.ndarray, 
                          frame_shape: Tuple[int, int]) -> Dict[str, Any]:
        # Reset status parkir
        for i in range(len(self.parking_areas)):
            self.parking_status[i] = False
        
        detected_objects = {2: 0, 3: 0}
        objects_in_parking = {2: 0, 3: 0}
        detection_boxes = []
        
        if not results or len(results) == 0:
            return {
                'detected_objects': detected_objects,
                'objects_in_parking': objects_in_parking,
                'detection_boxes': detection_boxes
            }
        
        result = results[0]
        if not hasattr(result, 'boxes') or len(result.boxes) == 0:
            return {
                'detected_objects': detected_objects,
                'objects_in_parking': objects_in_parking,
                'detection_boxes': detection_boxes
            }
        
        current_objects = {}
        
        for box in result.boxes:
            class_id = int(box.cls[0])
            if class_id not in self.object_labels:
                continue
            
            detected_objects[class_id] += 1
            
            # Dapatkan koordinat box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            
            # Cek apakah objek berada di area parkir
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Pastikan koordinat dalam batas frame
            center_x = max(0, min(center_x, parking_mask.shape[1] - 1))
            center_y = max(0, min(center_y, parking_mask.shape[0] - 1))
            
            area_id = parking_mask[center_y, center_x]
            in_parking = area_id > 0
            
            if in_parking:
                objects_in_parking[class_id] += 1
                self.parking_status[area_id - 1] = True
            
            # Simpan informasi deteksi
            detection_info = {
                'bbox': (x1, y1, x2, y2),
                'class_id': class_id,
                'confidence': confidence,
                'in_parking': in_parking,
                'area_id': area_id - 1 if in_parking else -1
            }
            
            # Tangani tracking ID jika tersedia
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id)
                detection_info['track_id'] = track_id
                current_objects[track_id] = detection_info
            
            detection_boxes.append(detection_info)
        
        # Update riwayat objek untuk temporal smoothing
        self._update_object_history(current_objects)
        
        return {
            'detected_objects': detected_objects,
            'objects_in_parking': objects_in_parking,
            'detection_boxes': detection_boxes
        }
    
    #Update riwayat pelacakan objek untuk temporal smoothing
    def _update_object_history(self, current_objects: Dict[int, Dict[str, Any]]) -> None:
        # Update objek saat ini
        for track_id, obj_data in current_objects.items():
            if track_id not in self.object_history:
                self.object_history[track_id] = {
                    'frames': 1,
                    'data': obj_data,
                    'consistent_frames': 0
                }
            else:
                prev_data = self.object_history[track_id]['data']
                self.object_history[track_id]['frames'] += 1
                
                # Cek apakah status parkir berubah
                if prev_data.get('in_parking', False) != obj_data['in_parking']:
                    self.object_history[track_id]['consistent_frames'] += 1
                    
                    # Update status hanya setelah frame konsisten
                    if self.object_history[track_id]['consistent_frames'] >= self.tracking_params['consistent_frames_required']:
                        self.object_history[track_id]['data'] = obj_data
                        self.object_history[track_id]['consistent_frames'] = 0
                else:
                    self.object_history[track_id]['consistent_frames'] = 0
                    self.object_history[track_id]['data'] = obj_data
        
        # Hapus objek lama
        current_ids = set(current_objects.keys())
        for track_id in list(self.object_history.keys()):
            if track_id not in current_ids:
                del self.object_history[track_id]
        
        # Batasi ukuran riwayat
        if len(self.object_history) > self.tracking_params['max_history_size']:
            oldest_ids = sorted(self.object_history.keys())[:len(self.object_history) - self.tracking_params['max_history_size']]
            for track_id in oldest_ids:
                del self.object_history[track_id]
    
    #Menggambar bounding box dan label pada frame
    def draw_detections(self, frame: np.ndarray, detection_boxes: List[Dict[str, Any]]) -> np.ndarray:
        for detection in detection_boxes:
            x1, y1, x2, y2 = detection['bbox']
            class_id = detection['class_id']
            confidence = detection['confidence']
            
            # Warna berdasarkan kelas dan status parkir
            if detection['in_parking']:
                color = (0, 0, 255)  # Merah untuk objek di area parkir
            else:
                color = (0, 165, 255) if class_id == 3 else (0, 255, 0)  # Orange untuk motor, Hijau untuk mobil
            
            # Gambar bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Gambar label
            label = f"{self.object_labels[class_id]}: {confidence:.2f}"
            if 'track_id' in detection:
                label += f" ID:{detection['track_id']}"
            
            # Background untuk teks
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame
    
    #Menggambar area parkir yang diskalakan pada frame
    def draw_parking_areas_scaled(self, frame: np.ndarray, parking_areas: List[np.ndarray]) -> np.ndarray:
        for i, area in enumerate(parking_areas):
            color = (0, 0, 255) if self.parking_status[i] else (0, 255, 0)
            
            # Gambar border
            cv2.polylines(frame, [area.astype(np.int32)], True, color, 2)
            
            # Gambar isian semi-transparan
            overlay = frame.copy()
            cv2.fillPoly(overlay, [area.astype(np.int32)], color)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            
            # Tambahkan nomor tempat parkir
            centroid = np.mean(area, axis=0).astype(int)
            cv2.putText(frame, f"P{i+1}", tuple(centroid), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    #Menggambar overlay informasi pada frame
    def draw_info_overlay(self, frame: np.ndarray, detected_objects: Dict[int, int], 
                         objects_in_parking: Dict[int, int], fps: float) -> np.ndarray:
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        # FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (10, y_offset), font, font_scale, (255, 255, 255), thickness)
        y_offset += 30
        
        # Total kendaraan
        total_vehicles = sum(detected_objects.values())
        cv2.putText(frame, f"Total Vehicles: {total_vehicles}", (10, y_offset), font, font_scale, (255, 255, 255), thickness)
        y_offset += 30
        
        # Kendaraan di parkir
        total_in_parking = sum(objects_in_parking.values())
        cv2.putText(frame, f"In Parking: {total_in_parking}", (10, y_offset), font, font_scale, (0, 0, 255), thickness)
        y_offset += 30
        
        # Rincian per jenis
        for class_id, label in self.object_labels.items():
            if detected_objects[class_id] > 0:
                cv2.putText(frame, f"{label}: {detected_objects[class_id]} (Parked: {objects_in_parking[class_id]})", 
                           (10, y_offset), font, 0.6, (255, 255, 255), thickness)
                y_offset += 25
        
        # Okupansi parkir
        if self.parking_areas:
            occupied_spots = sum(self.parking_status.values())
            cv2.putText(frame, f"Parking: {occupied_spots}/{len(self.parking_areas)} occupied", 
                       (10, y_offset), font, 0.6, (255, 255, 0), thickness)
        
        return frame
    
    #Mengirim data deteksi ke Firebase
    def send_to_firebase(self, detected_objects: Dict[int, int], objects_in_parking: Dict[int, int]) -> bool:
        try:
            total_vehicles = sum(detected_objects.values())
            total_in_parking = sum(objects_in_parking.values())
            
            firebase_data = {
                'Car': detected_objects[2],
                'Motorcycle': detected_objects[3],
                'total_vehicles': total_vehicles,
                'Car_in_parking': objects_in_parking[2],
                'Motorcycle_in_parking': objects_in_parking[3],
                'total_in_parking': total_in_parking,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # Tambahkan status slot parkir individual
            for i, status in self.parking_status.items():
                firebase_data[f'parking_spot_{i}'] = 'occupied' if status else 'empty'
            
            db.reference('parking_detection').set(firebase_data)
            return True
            
        except Exception as e:
            logger.error(f"Firebase update failed: {e}")
            return False
        
    #Memulai loop deteksi utama
    def start_detection(self) -> None:
        logger.info("Starting detection system...")
        
        if self.model is None:
            logger.error("YOLO model not loaded")
            return
        
        self.camera = self.setup_camera()
        if self.camera is None:
            logger.error("Cannot initialize camera")
            return
        
        # Dapatkan properti kamera yang sebenarnya
        camera_width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        camera_height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Camera resolution: {camera_width}x{camera_height}")
        
        # Set ukuran window display ke ukuran yang wajar
        display_width = 1280
        display_height = 720
        
        # Buat window bernama dengan ukuran spesifik
        cv2.namedWindow("Parking Detection System", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Parking Detection System", display_width, display_height)
        
        # Muat area parkir
        if not self.load_parking_areas(camera_width, camera_height):
            logger.warning("No parking areas loaded, continuing without area detection")
        
        # Inisialisasi variabel
        fps_counter = 0
        fps_start_time = time.time()
        frame_count = 0
        last_firebase_update = 0
        firebase_update_interval = 2  # Update Firebase setiap 2 detik
        
        try:
            while True:
                success, frame = self.camera.read()
                if not success:
                    logger.warning("Failed to read frame, attempting reconnection...")
                    self.camera.release()
                    self.camera = self.setup_camera()
                    if self.camera is None:
                        break
                    continue
                
                frame_count += 1
                current_time = time.time()
                
                # Buat mask area parkir
                parking_mask = None
                if self.parking_areas:
                    parking_mask = self.create_parking_mask(frame.shape)
                else:
                    parking_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                
                # Jalankan deteksi YOLO
                results = self.model.track(
                    frame,
                    classes=self.detection_params['classes'],
                    conf=self.detection_params['conf_threshold'],
                    iou=self.detection_params['iou_threshold'],
                    imgsz=self.detection_params['imgsz'],
                    persist=True
                )
                
                # Proses deteksi
                detection_results = self.process_detections(results, parking_mask, frame.shape)
                
                # Buat frame display dengan scaling yang tepat
                # Skala frame untuk display sambil mempertahankan aspect ratio
                frame_height, frame_width = frame.shape[:2]
                
                # Hitung faktor skala untuk muat window display
                scale_x = display_width / frame_width
                scale_y = display_height / frame_height
                scale = min(scale_x, scale_y)  # Gunakan skala lebih kecil untuk mempertahankan aspect ratio
                
                # Hitung dimensi baru
                new_width = int(frame_width * scale)
                new_height = int(frame_height * scale)
                
                # Resize frame untuk display
                display_frame = cv2.resize(frame, (new_width, new_height))
                
                # Skala area parkir untuk display
                display_parking_areas = []
                if self.parking_areas:
                    for area in self.parking_areas:
                        scaled_area = area * scale
                        display_parking_areas.append(scaled_area)
                
                # Gambar area parkir pada frame yang diskalakan
                if display_parking_areas:
                    display_frame = self.draw_parking_areas_scaled(display_frame, display_parking_areas)
                
                # Skala kotak deteksi untuk display
                scaled_detection_boxes = []
                for detection in detection_results['detection_boxes']:
                    scaled_detection = detection.copy()
                    x1, y1, x2, y2 = detection['bbox']
                    scaled_detection['bbox'] = (
                        int(x1 * scale), int(y1 * scale),
                        int(x2 * scale), int(y2 * scale)
                    )
                    scaled_detection_boxes.append(scaled_detection)
                
                # Gambar deteksi pada frame yang diskalakan
                display_frame = self.draw_detections(display_frame, scaled_detection_boxes)
                
                # Hitung FPS
                fps_counter += 1
                if current_time - fps_start_time >= 1.0:
                    fps = fps_counter / (current_time - fps_start_time)
                    fps_counter = 0
                    fps_start_time = current_time
                else:
                    fps = fps_counter / max(current_time - fps_start_time, 0.001)
                
                # Buat canvas hitam untuk window display
                canvas = np.zeros((display_height, display_width, 3), dtype=np.uint8)
                
                # Pusatkan frame yang diskalakan pada canvas
                y_offset = (display_height - new_height) // 2
                x_offset = (display_width - new_width) // 2
                canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = display_frame
                
                # Gambar overlay info pada canvas
                canvas = self.draw_info_overlay(
                    canvas,
                    detection_results['detected_objects'],
                    detection_results['objects_in_parking'],
                    fps
                )
                
                # Update Firebase secara berkala
                if current_time - last_firebase_update >= firebase_update_interval:
                    self.send_to_firebase(
                        detection_results['detected_objects'],
                        detection_results['objects_in_parking']
                    )
                    last_firebase_update = current_time
                
                # Tampilkan frame
                cv2.imshow("Parking Detection System", canvas)
                
                # Cek untuk keluar
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Exit requested by user")
                    break
                elif key == ord(' '):  # Spacebar untuk pause
                    cv2.waitKey(0)
        
        except KeyboardInterrupt:
            logger.info("Detection interrupted by user")
        except Exception as e:
            logger.error(f"Unexpected error in detection loop: {e}")
        finally:
            if self.camera:
                self.camera.release()
            cv2.destroyAllWindows()
            logger.info("Detection system stopped")

#Menjalankan fungsi deteksi kendaraan dengan sistem menu
def main():
    system = ParkingDetectionSystem()
    
    while True:
        print("\n" + "="*50)
        print("    PARKING DETECTION SYSTEM")
        print("="*50)
        print("1. Start Detection")
        print("2. Create Parking Areas")
        print("3. Exit")
        print("-"*50)
        
        try:
            choice = input("Select option (1-3): ").strip()
            
            if choice == "1":
                system.start_detection()
            elif choice == "2":
                if system.create_bounding_boxes():
                    print("✓ Parking areas created successfully!")
                else:
                    print("✗ Failed to create parking areas")
            elif choice == "3":
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please select 1-3.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Unexpected error in main menu: {e}")

if __name__ == "__main__":
    main()