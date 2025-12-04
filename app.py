import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import butter, filtfilt, detrend
from scipy.fft import rfft, rfftfreq
import time
from collections import deque

# =============================
# Konfigurasi umum
# =============================
WINDOW_SECONDS = 10          # panjang sliding window (detik)
FPS_ESTIMATE_SEC = 10        # minimal durasi sinyal sebelum mulai hitung BPM
MIN_HR_BPM = 0.8             # minimal frekuensi (Hz) dalam bentuk "bpm" di kode awal
MAX_HR_BPM = 240             # 240 bpm ~ 4.0 Hz

# Ukuran area plot di dalam frame
PLOT_WIDTH = 300
PLOT_HEIGHT = 100
PLOT_MARGIN = 10  # jarak dari tepi

# =============================
# Fungsi bantu pemrosesan sinyal
# =============================
def bandpass_filter(signal, fs, low_hz=0.8, high_hz=4.0, order=4):
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = butter(order, [low, high], btype='bandpass')
    return filtfilt(b, a, signal)

def estimate_bpm_from_signal(signal, fs):
    n = len(signal)
    sig = detrend(signal, type='linear')
    sig = bandpass_filter(sig, fs, low_hz=0.8, high_hz=4.0)

    yf = rfft(sig)
    xf = rfftfreq(n, 1.0 / fs)

    min_hz = MIN_HR_BPM / 60.0
    max_hz = MAX_HR_BPM / 60.0
    valid_idx = np.where((xf >= min_hz) & (xf <= max_hz))[0]
    if len(valid_idx) == 0:
        return None

    idx_peak = valid_idx[np.argmax(np.abs(yf[valid_idx]))]
    peak_freq_hz = xf[idx_peak]
    bpm = peak_freq_hz * 60.0
    return bpm

# =============================
# Fungsi untuk menggambar waveform di frame
# =============================
def draw_rppg_waveform(frame, signal):
    """
    Gambar waveform rPPG (green_buffer) di dalam frame (pojok kanan bawah).
    signal: 1D numpy array
    """
    if len(signal) < 2:
        return frame

    h, w, _ = frame.shape

    # Tentukan ROI plot (pojok kanan bawah)
    x2 = w - PLOT_MARGIN
    x1 = x2 - PLOT_WIDTH
    y2 = h - PLOT_MARGIN
    y1 = y2 - PLOT_HEIGHT

    # Pastikan indeks valid
    x1 = max(x1, 0)
    y1 = max(y1, 0)

    # Background semi-transparan
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    alpha = 0.4  # transparansi
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Normalisasi sinyal ke tinggi plot
    sig = np.array(signal, dtype=np.float32)
    sig = sig - np.mean(sig)
    if np.std(sig) > 1e-6:
        sig = sig / (3 * np.std(sig))  # skala supaya tidak kepotong
    sig = np.clip(sig, -1.0, 1.0)

    # Map ke koordinat pixel (0 -> tengah vertikal)
    # y_pixel = y2 - (normalized+1)/2 * PLOT_HEIGHT  (dibalik karena origin di atas)
    xs = np.linspace(x1, x2, len(sig)).astype(int)
    ys = (y2 - ((sig + 1.0) / 2.0) * PLOT_HEIGHT).astype(int)

    # Bangun polyline
    pts = np.stack([xs, ys], axis=1)
    pts = pts.reshape((-1, 1, 2))

    cv2.polylines(frame, [pts], isClosed=False, color=(0, 255, 0), thickness=2)

    # Judul kecil
    cv2.putText(frame, "rPPG waveform", (x1 + 5, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return frame

# =============================
# Fungsi bantu segmentasi kulit di YCrCb
def get_skin_mask_ycrcb(bgr_roi):

    if bgr_roi.size == 0:
        return None

    ycrcb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    # Rentang umum skin di YCrCb (bisa di-tune untuk kondisi kamu)
    # Y: kecerahan, Cr/Cb: chrominance
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)

    mask = cv2.inRange(ycrcb, lower, upper)

    # Sedikit morfologi untuk merapikan
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return mask

# =============================
# Inisialisasi MediaPipe & OpenCV
# =============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Tidak dapat membuka webcam.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 0:
    fps = 30.0

max_buffer_len = int(WINDOW_SECONDS * fps)
green_buffer = deque(maxlen=max_buffer_len)
time_buffer = deque(maxlen=max_buffer_len)

last_bpm = None
last_bpm_time = 0.0

print("Tekan 'q' pada jendela video untuk keluar.")

# =============================
# Loop utama real-time
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari webcam.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        forehead_landmark_ids = [
            109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136,
            150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288,
            361, 323, 454, 356, 389, 251, 284, 332, 297, 338, 10
        ]

        xs, ys = [], []
        for idx, lm in enumerate(face_landmarks.landmark):
            if idx in forehead_landmark_ids:
                x = int(lm.x * w)
                y = int(lm.y * h)
                xs.append(x)
                ys.append(y)

        if xs and ys:
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            pad = 10
            x_min = max(x_min - pad, 0)
            x_max = min(x_max + pad, w - 1)
            y_min = max(y_min - pad, 0)
            y_max = min(y_max + pad, h - 1)

            roi = frame[y_min:y_max, x_min:x_max]

            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)

            # setelah menghitung x_min, x_max, y_min, y_max
        if roi.size != 0:
            # ==== skin segmentation di YCrCb ====
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            lower = np.array([0, 135, 85], dtype=np.uint8)
            upper = np.array([255, 180, 135], dtype=np.uint8)
            skin_mask = cv2.inRange(ycrcb, lower, upper)

            # pastikan ada cukup piksel kulit
            if np.count_nonzero(skin_mask) > 50:
                roi_float = roi.astype(np.float32) / 255.0
                R = roi_float[:, :, 2][skin_mask > 0]
                G = roi_float[:, :, 1][skin_mask > 0]
                B = roi_float[:, :, 0][skin_mask > 0]

                r_mean = np.mean(R)
                g_mean = np.mean(G)
                b_mean = np.mean(B)

                # ==== POS single-frame (versi praktis) ====
                X = r_mean - b_mean
                Y = g_mean + b_mean - 2.0 * r_mean

                if 'X_buffer' not in globals():
                    X_buffer = deque(maxlen=30)
                    Y_buffer = deque(maxlen=30)
                X_buffer.append(X)
                Y_buffer.append(Y)

                if len(Y_buffer) > 5 and np.std(Y_buffer) > 1e-6:
                    alpha = np.std(X_buffer) / np.std(Y_buffer)
                    
                else:
                    alpha = 1.0

                rppg_val = X - alpha * Y  # sinyal POS

                t = time.time()
                green_buffer.append(rppg_val)  # sekarang buffer berisi sinyal POS
                time_buffer.append(t)
                
    # Estimasi BPM
    if len(green_buffer) >= int(FPS_ESTIMATE_SEC * fps):
        times = np.array(time_buffer)
        if len(times) > 1:
            dt = np.mean(np.diff(times))
            fs_est = 1.0 / dt
        else:
            fs_est = fps

        sig = np.array(green_buffer, dtype=np.float64)
        bpm = estimate_bpm_from_signal(sig, fs_est)
        now = time.time()
        if bpm is not None and (now - last_bpm_time > 1.0):
            last_bpm = bpm
            last_bpm_time = now

    # Tampilkan BPM di layar video
    if last_bpm is not None:
        text = f"HR: {last_bpm:.1f} BPM"
    else:
        text = "HR: Mengestimasi..."
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

    # Gambar waveform rPPG di dalam frame
    if len(green_buffer) > 0:
        frame = draw_rppg_waveform(frame, green_buffer)

    cv2.imshow("rPPG Real-time", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()




