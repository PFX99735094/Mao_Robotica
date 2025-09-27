import cv2
import mediapipe as mp
import serial
import math
import numpy as np
import time

# Configuração da porta serial (substitua 'COM3' pela porta correta)
try:
    ser = serial.Serial('COM5', 9600, timeout=1)
    time.sleep(2)  # Aguarda a conexão serial
except serial.SerialException as e:
    print(f"Erro de conexão serial: {e}")
    exit()

def move_servo(servo_num, angle):
    """Envia o comando para mover um servo."""
    ser.write(f"{servo_num} {angle}\n".encode())

def calculate_angle(point1, point2, point3):
    """Calcula o ângulo entre três pontos."""
    vector1 = (point1.x - point2.x, point1.y - point2.y)
    vector2 = (point3.x - point2.x, point3.y - point2.y)
    dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]
    magnitude1 = math.sqrt(vector1[0] ** 2 + vector1[1] ** 2)
    magnitude2 = math.sqrt(vector2[0] ** 2 + vector2[1] ** 2)
    angle_radians = math.acos(dot_product / (magnitude1 * magnitude2))
    angle_degrees = math.degrees(angle_radians)
    return angle_degrees

def dedo_angles(hand_landmarks):
    """Calcula os ângulos dos dedos."""
    angles = {}
    fingers = {
        'dedo1': [2, 3, 4],
        'dedo2': [5, 6, 8],
        'dedo3': [9, 10, 12],
        'dedo4': [13, 14, 16],
        'dedo5': [17, 18, 20]
    }

    for finger_name, points in fingers.items():
        angles[finger_name] = calculate_angle(
            hand_landmarks.landmark[points[0]],
            hand_landmarks.landmark[points[1]],
            hand_landmarks.landmark[points[2]]
        )
    return angles

# Configuração do MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

# Suavização dos movimentos
smooth_angles = {f'dedo{i+1}': 0 for i in range(5)}
alpha = 0.3  # Ajuste para controlar a suavização

# Mapeamento Individual dos Servos (ajuste conforme necessário)
servo_mapeamento = {
    'dedo1': [200, 0], # Ajuste para o dedo 1
    'dedo2': [0, 130], # Ajuste para o dedo 2 (inverte)
    'dedo3': [130, 0], # Ajuste para o dedo 3
    'dedo4': [0, 130], # Ajuste para o dedo 4 (inverte)
    'dedo5': [180, 0]  # Ajuste para o dedo 5
}

with mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        results = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                angles = dedo_angles(hand_landmarks)

                for i, (servo_name, angle) in enumerate(angles.items()):
                    min_angle, max_angle = servo_mapeamento[servo_name]
                    servo_angle = int(np.interp(angle, [0, 170], [min_angle, max_angle]))
                    smooth_angles[servo_name] = int(alpha * servo_angle + (1 - alpha) * smooth_angles[servo_name])
                    smooth_angles[servo_name] = max(0, min(180, smooth_angles[servo_name]))
                    move_servo(i + 1, smooth_angles[servo_name]) #i+1 corresponde ao numero do servo.

                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.imshow('Hand Tracking', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
ser.close()