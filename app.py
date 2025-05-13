import cv2
from ultralytics import YOLO, solutions
import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import time
import numpy as np
import json

# Inisialisasi Firebase
cred = credentials.Certificate('tugasakhir-2a01a-firebase-adminsdk-fbsvc-4d66a56687.json')
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://tugasakhir-2a01a-default-rtdb.asia-southeast1.firebasedatabase.app'
})

# Dictionary untuk label objek (hanya mobil dan motor)
object_labels = {
    2: "Car",
    3: "Motorcycle"
}

# Load model YOLO
model = YOLO('best.pt')

def setup_camera():
    webcamera = cv2.VideoCapture(1)
    webcamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    webcamera.set(cv2.CAP_PROP_FPS, 30)
    webcamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    webcamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not webcamera.isOpened():
        print("Error: Tidak dapat terhubung ke DroidCam USB")
        print("Coba ganti nomor port (1, 2, atau 3)")
        return None
    return webcamera

def create_bounding_boxes():
    print("\nMemulai pembuatan Bounding Boxes baru...")
    webcamera = setup_camera()
    if webcamera is None:
        return
    
    ret, first_frame = webcamera.read()
    if not ret:
        print("Tidak bisa mendapatkan frame pertama")
        return
    
    # Simpan frame asli tanpa preprocessing dan resize
    cv2.imwrite('reference_frame.jpg', first_frame)
    
    # Gunakan frame asli untuk pembuatan bounding box, tanpa resize
    cv2.imwrite('first_frame.jpg', first_frame)
    
    parking_selector = solutions.ParkingPtsSelection()
    parking_points = parking_selector(source='first_frame.jpg')
    
    # Simpan koordinat asli tanpa scaling
    if parking_points and len(parking_points) > 0:
        # Simpan koordinat dalam resolusi asli kamera
        with open('bounding_boxes.json', 'w') as f:  # Langsung write, tidak perlu read dulu
            json_data = []
            for points in parking_points:
                json_data.append({"points": points.tolist()})
            
            # Tambahkan informasi resolusi
            json_data.append({
                "original_resolution": {
                    "width": int(webcamera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(webcamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                }
            })
            json.dump(json_data, f)
    
    webcamera.release()
    cv2.destroyAllWindows()
    print("Bounding boxes berhasil dibuat!")
    return

def preprocess_frame(frame):
    # Hanya resize frame tanpa mengubah kualitas gambar
    frame = cv2.resize(frame, (960, 540))
    return frame

def start_detection():
    print("\nMemulai program deteksi...")
    webcamera = setup_camera()
    if webcamera is None:
        return
    
    try:
        with open('bounding_boxes.json', 'r') as f:
            parking_data = json.load(f)
            parking_areas = []
            
            # Dapatkan resolusi asli dari kamera saat ini
            current_width = int(webcamera.get(cv2.CAP_PROP_FRAME_WIDTH))
            current_height = int(webcamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Cek apakah ada informasi resolusi
            original_width = current_width  # Default ke resolusi saat ini
            original_height = current_height
            
            for item in parking_data:
                if isinstance(item, dict):
                    if "original_resolution" in item:
                        original_width = item["original_resolution"]["width"]
                        original_height = item["original_resolution"]["height"]
                    elif "points" in item:
                        points = np.array(item["points"], dtype=np.float32)
                        # Sesuaikan koordinat jika resolusi berbeda
                        if original_width != current_width or original_height != current_height:
                            points[:, 0] = points[:, 0] * current_width / original_width
                            points[:, 1] = points[:, 1] * current_height / original_height
                        parking_areas.append(points)
            
            print(f"Resolusi original: {original_width}x{original_height}")
            print(f"Resolusi saat ini: {current_width}x{current_height}")
            print(f"Area parkir berhasil dimuat: {len(parking_areas)} area ditemukan")
            
    except Exception as e:
        print(f"Error membaca bounding_boxes.json: {e}")
        print("Melanjutkan tanpa area parkir tertentu")
        parking_areas = []

    # Inisialisasi variabel
    prev_time = 0
    parking_status = {i: False for i in range(len(parking_areas))}
    object_history = {}  # Untuk menyimpan history deteksi
    
    # Ukuran frame yang digunakan untuk deteksi
    detection_width = 960  # Tingkatkan resolusi
    detection_height = 540

    while True:
        success, frame = webcamera.read()
        if not success:
            print("Gagal membaca frame, mencoba reconnect...")
            webcamera.release()
            webcamera = setup_camera()
            continue
        
        # Gunakan frame asli untuk display
        display_frame = frame.copy()
        
        # Buat salinan untuk deteksi
        detection_frame = cv2.resize(frame, (640, 360))  # Resize hanya untuk deteksi
        
        # Buat parking mask menggunakan ukuran frame asli
        parking_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        if parking_areas:
            for i, area in enumerate(parking_areas):
                cv2.fillPoly(parking_mask, [area.astype(np.int32)], i+1)
        
        # Reset status parkir
        for i in range(len(parking_areas)):
            parking_status[i] = False
        
        # Deteksi dengan YOLO pada frame yang diproses
        results = model.track(detection_frame, 
                            classes=[2, 3],
                            conf=0.25,
                            iou=0.45,
                            imgsz=640)
        
        if results and len(results) > 0:
            result = results[0]
            
            # Inisialisasi penghitung
            detected_objects = {2: 0, 3: 0}  # Hanya mobil dan motor
            objects_in_parking = {2: 0, 3: 0}
            
            if hasattr(result, 'boxes') and len(result.boxes) > 0:
                current_objects = {}
                
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    detected_objects[class_id] += 1
                    
                    # Cek posisi objek
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Skala koordinat ke ukuran display
                    x1 = int(x1 * display_frame.shape[1] / detection_frame.shape[1])
                    y1 = int(y1 * display_frame.shape[0] / detection_frame.shape[0])
                    x2 = int(x2 * display_frame.shape[1] / detection_frame.shape[1])
                    y2 = int(y2 * display_frame.shape[0] / detection_frame.shape[0])
                    
                    # Warna berdasarkan kelas
                    color = (0, 165, 255) if class_id == 3 else (0, 255, 0)
                    
                    # Gambar box
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Label
                    label = f"{object_labels[class_id]}: {float(box.conf[0]):.2f}"
                    cv2.putText(display_frame, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Optimasi: Cek posisi objek dengan mask tunggal
                    if parking_areas:
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        area_id = parking_mask[center_y, center_x]
                        if area_id > 0:
                            objects_in_parking[class_id] += 1
                            parking_status[area_id-1] = True
                    
                    # Jika ada ID tracking
                    if hasattr(box, 'id') and box.id is not None:
                        track_id = int(box.id)
                        current_objects[track_id] = {
                            'class_id': class_id,
                            'conf': float(box.conf),
                            'in_parking': False  # Default
                        }
                        
                        # Update status parkir
                        if area_id > 0:
                            current_objects[track_id]['in_parking'] = True
                
                # Temporal smoothing - hanya update status jika konsisten beberapa frame
                for track_id, obj_data in current_objects.items():
                    if track_id not in object_history:
                        object_history[track_id] = {'frames': 1, 'data': obj_data}
                    else:
                        # Update history
                        prev_data = object_history[track_id]['data']
                        object_history[track_id]['frames'] += 1
                        
                        # Jika status parkir berubah, perlu konfirmasi beberapa frame
                        if prev_data['in_parking'] != obj_data['in_parking']:
                            # Butuh 3 frame konsisten untuk mengubah status
                            if object_history[track_id].get('consistent_frames', 0) >= 3:
                                object_history[track_id]['data']['in_parking'] = obj_data['in_parking']
                                object_history[track_id]['consistent_frames'] = 0
                            else:
                                object_history[track_id]['consistent_frames'] = object_history[track_id].get('consistent_frames', 0) + 1
                
                # Hapus objek yang tidak terdeteksi lagi
                current_ids = set(current_objects.keys())
                for track_id in list(object_history.keys()):
                    if track_id not in current_ids:
                        object_history.pop(track_id, None)
            
            # Gambar area parkir pada frame asli dengan transparansi yang lebih rendah
            for i, area in enumerate(parking_areas):
                # Skala area ke ukuran display
                scaled_area = area.copy()
                scaled_area[:, 0] = scaled_area[:, 0] * display_frame.shape[1] / original_width
                scaled_area[:, 1] = scaled_area[:, 1] * display_frame.shape[0] / original_height
                scaled_area = scaled_area.astype(np.int32)
                
                color = (0, 0, 255) if parking_status[i] else (0, 255, 0)
                cv2.polylines(display_frame, [scaled_area], True, color, 2)
                
                # Area transparan dengan transparansi yang lebih rendah (0.2 alih-alih 0.3)
                overlay = display_frame.copy()
                cv2.fillPoly(overlay, [scaled_area], color)
                cv2.addWeighted(overlay, 0.2, display_frame, 0.8, 0, display_frame)
            
            # Tampilkan informasi
            y_offset = 50
            total_vehicles = sum(detected_objects.values())
            total_in_parking = sum(objects_in_parking.values())
            
            # Informasi di layar
            cv2.putText(display_frame, f"Kendaraan di Parkir: {total_in_parking}", (50, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            y_offset += 30
            
            cv2.putText(display_frame, f"Total Kendaraan: {total_vehicles}", (50, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
            y_offset += 30
            
            # Detail kendaraan dalam parkir
            for class_id, count in objects_in_parking.items():
                if count > 0:
                    label = object_labels[class_id]
                    cv2.putText(display_frame, f"{label} dalam parkir: {count}", (50, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                    y_offset += 30
            
            # FPS
            new_time = time.time()
            fps = 1/(new_time-prev_time)
            prev_time = new_time
            cv2.putText(display_frame, f"FPS: {int(fps)}", (50, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
            
            # Tampilkan frame tanpa pemrosesan tambahan
            cv2.imshow("Live Camera", display_frame)

            try:
                # Data untuk Firebase
                firebase_data = {
                    'Car': detected_objects[2],
                    'Motorcycle': detected_objects[3],
                    'total_vehicles': total_vehicles,
                    'Car_in_parking': objects_in_parking[2],
                    'Motorcycle_in_parking': objects_in_parking[3],
                    'total_in_parking': total_in_parking,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                
                # Tambah status setiap spot parkir
                for i, status in parking_status.items():
                    firebase_data[f'parking_spot_{i}'] = 'occupied' if status else 'empty'
                
                db.reference('parking_detection').set(firebase_data)
            except Exception as e:
                print(f"Error saat mengirim data ke Firebase: {e}")

        if cv2.waitKey(1) == ord('q'):
            break

    webcamera.release()
    cv2.destroyAllWindows()

def main_menu():
    while True:
        print("\n=== MENU UTAMA ===")
        print("1. Mulai Program Deteksi")
        print("2. Buat Bounding Box Baru")
        print("3. Keluar")
        
        pilihan = input("Pilih menu (1-3): ")
        
        if pilihan == "1":
            start_detection()
        elif pilihan == "2":
            create_bounding_boxes()
        elif pilihan == "3":
            print("Program selesai.")
            break
        else:
            print("Pilihan tidak valid. Silakan coba lagi.")

if __name__ == "__main__":
    # Jalankan menu utama
    main_menu()
