"""
Detector de Personas con YOLO
Proyecto Gr6systems - Visión por Computadora
Autor: Gronick
Fecha: Marzo 2026
"""
# ==================== LIBRERIAS =================================

import cv2                    # OpenCV para visión por computadora
from ultralytics import YOLO  # YOLO para detección de objetos
import time                   # Para cálculos de tiempo (FPS)

# ==================== CONFIGURACIÓN INICIAL ====================

print("=" * 50)
print("DETECTOR DE PERSONAS CON YOLO")
print("=" * 50)

# 1. Cargar modelo YOLO pre-entrenado
print("1. Cargando modelo YOLO...")
model = YOLO('yolo11n.pt')  # Modelo nano (rápido y liviano)
print("   ✓ Modelo cargado correctamente")

# 2. Abrir cámara
print("2. Intentando abrir la cámara...")
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # Índice 1 = cámara secundaria

if not cap.isOpened():
    print("   ✗ Error: No se pudo acceder a la cámara")
    print("   Sugerencia: Verifica que la cámara esté conectada y no esté en uso")
    exit()

# 3. Configurar resolución para mejor rendimiento
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("   ✓ Cámara configurada a 640x480")

print("\n✓ Sistema listo. Presiona 'q' para salir\n")

# ==================== VARIABLES DE CONTROL ====================

fps_counter = 0      # Contador de fotogramas
fps_timer = time.time()  # Temporizador para FPS

# ==================== BUCLE PRINCIPAL ====================

while True:
    # Capturar fotograma
    ret, frame = cap.read()
    
    if not ret:
        print("⚠ Frame perdido, reintentando...")
        time.sleep(0.05)
        continue
    
    # Detectar objetos con YOLO
    results = model(frame, conf=0.5, verbose=False)
    boxes = results[0].boxes
    
    # Contador de personas
    personas_count = 0
    
    # Procesar cada detección
    for box in boxes:
        # Obtener coordenadas del rectángulo
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Obtener clase y confianza
        clase = int(box.cls[0])
        confianza = float(box.conf[0])
        
        # Si es persona (clase 0)
        if clase == 0:
            personas_count += 1
            
            # Dibujar rectángulo verde
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Mostrar texto con confianza
            texto = f"Persona {confianza:.2f}"
            cv2.putText(frame, texto, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # ==================== INFORMACIÓN EN PANTALLA ====================
    
    # Contador de personas (rojo)
    cv2.putText(frame, f"Personas: {personas_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # Cálculo y visualización de FPS
    fps_counter += 1
    if time.time() - fps_timer >= 1.0:
        fps = fps_counter
        fps_counter = 0
        fps_timer = time.time()
        cv2.putText(frame, f"FPS: {fps}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # Instrucción de salida (blanco)
    cv2.putText(frame, "Presiona Q para salir", (10, frame.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Mostrar el fotograma procesado
    cv2.imshow('Detector YOLO - Personas', frame)
    
    # Salir con tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================== LIMPIEZA ====================

cap.release()
cv2.destroyAllWindows()
print("\n✓ Programa cerrado correctamente")