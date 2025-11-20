"""
Script simple para verificar la detección del contorno de la tarjeta
Muestra paso a paso el proceso de detección
"""

# ¿Para qué sirve? Para debugging de la detección de la tarjeta (si no la encuentra).

#   ¿Qué hace?
#   1. Tomas una foto
#   2. Muestra paso a paso el proceso de detección:
#     - Imagen original
#     - Escala de grises
#     - Blur gaussiano
#     - Detección de bordes (Canny)
#     - Bordes dilatados
#     - Bordes procesados
#     - Todos los contornos encontrados
#     - Top 5 contornos más grandes
#     - El mejor contorno seleccionado
#   3. Guarda todo en debug_deteccion/
#   4. Muestra análisis de cada contorno (área, vértices, aspect ratio)
  
import cv2
import numpy as np
import os

def visualizar_deteccion(ruta_imagen):
    """
    Muestra el proceso de detección de la tarjeta paso a paso
    """
    os.makedirs('debug_deteccion', exist_ok=True)

    # Leer imagen
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        print(f"Error: No se pudo leer la imagen en {ruta_imagen}")
        return

    h, w = imagen.shape[:2]
    print(f"Imagen cargada: {w}x{h} píxeles")

    # 1. Guardar original
    cv2.imwrite('debug_deteccion/01_original.jpg', imagen)

    # 2. Convertir a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    cv2.imwrite('debug_deteccion/02_gris.jpg', gris)

    # 3. Aplicar blur
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    cv2.imwrite('debug_deteccion/03_blur.jpg', blur)

    # 4. Detección de bordes
    bordes = cv2.Canny(blur, 30, 100)
    cv2.imwrite('debug_deteccion/04_bordes.jpg', bordes)

    # 5. Dilatar y erosionar
    kernel = np.ones((3, 3), np.uint8)
    bordes_dilatados = cv2.dilate(bordes, kernel, iterations=2)
    cv2.imwrite('debug_deteccion/05_bordes_dilatados.jpg', bordes_dilatados)

    bordes_procesados = cv2.erode(bordes_dilatados, kernel, iterations=1)
    cv2.imwrite('debug_deteccion/06_bordes_procesados.jpg', bordes_procesados)

    # 6. Encontrar contornos
    contornos, _ = cv2.findContours(bordes_procesados, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\nContornos encontrados: {len(contornos)}")

    # Dibujar todos los contornos
    img_contornos = imagen.copy()
    cv2.drawContours(img_contornos, contornos, -1, (0, 255, 0), 2)
    cv2.imwrite('debug_deteccion/07_todos_contornos.jpg', img_contornos)

    # 7. Analizar los 5 contornos más grandes
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:5]

    print("\n" + "="*60)
    print("ANÁLISIS DE LOS 5 CONTORNOS MÁS GRANDES")
    print("="*60)

    img_top5 = imagen.copy()

    for i, contorno in enumerate(contornos):
        area = cv2.contourArea(contorno)
        perimetro = cv2.arcLength(contorno, True)
        porcentaje = (area / (h * w)) * 100

        # Aproximar a polígono
        epsilon = 0.02 * perimetro
        aprox = cv2.approxPolyDP(contorno, epsilon, True)

        # Bounding rect
        x, y, w_rect, h_rect = cv2.boundingRect(contorno)
        aspect_ratio = float(w_rect) / h_rect if h_rect > 0 else 0

        print(f"\nContorno #{i+1}:")
        print(f"  Área: {area:.0f} píxeles² ({porcentaje:.1f}% de la imagen)")
        print(f"  Perímetro: {perimetro:.0f} píxeles")
        print(f"  Vértices: {len(aprox)}")
        print(f"  Bounding rect: {w_rect}x{h_rect}")
        print(f"  Aspect ratio: {aspect_ratio:.2f}")

        # Dibujar cada contorno con un color diferente
        color = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)][i]
        cv2.drawContours(img_top5, [contorno], -1, color, 3)

        # Dibujar número
        M = cv2.moments(contorno)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(img_top5, f"#{i+1}", (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imwrite('debug_deteccion/08_top5_contornos.jpg', img_top5)

    # 8. Intentar detectar el mejor contorno (rectangular, horizontal)
    print("\n" + "="*60)
    print("BÚSQUEDA DEL MEJOR CONTORNO")
    print("="*60)

    mejor_contorno = None
    mejor_score = 0

    for i, contorno in enumerate(contornos):
        area = cv2.contourArea(contorno)
        perimetro = cv2.arcLength(contorno, True)
        porcentaje = (area / (h * w)) * 100

        epsilon = 0.02 * perimetro
        aprox = cv2.approxPolyDP(contorno, epsilon, True)

        x, y, w_rect, h_rect = cv2.boundingRect(contorno)
        aspect_ratio = float(w_rect) / h_rect if h_rect > 0 else 0

        # Calcular score
        score = 0

        # +30 puntos si tiene 4 vértices
        if len(aprox) == 4:
            score += 30

        # +20 puntos si ocupa más del 20% de la imagen
        if porcentaje > 20:
            score += 20

        # +30 puntos si el aspect ratio es horizontal (1.3 - 1.8)
        if 1.3 <= aspect_ratio <= 1.8:
            score += 30

        # +10 puntos si ocupa más del 40%
        if porcentaje > 40:
            score += 10

        # +10 puntos si tiene entre 4 y 6 vértices
        if 4 <= len(aprox) <= 6:
            score += 10

        print(f"\nContorno #{i+1} - Score: {score}/100")
        print(f"  ✓ 4 vértices: {len(aprox) == 4}")
        print(f"  ✓ >20% área: {porcentaje > 20}")
        print(f"  ✓ Aspect ratio 1.3-1.8: {1.3 <= aspect_ratio <= 1.8}")

        if score > mejor_score:
            mejor_score = score
            mejor_contorno = contorno

    # 9. Dibujar el mejor contorno
    if mejor_contorno is not None:
        img_mejor = imagen.copy()
        cv2.drawContours(img_mejor, [mejor_contorno], -1, (0, 255, 0), 5)

        # Dibujar puntos de las esquinas
        epsilon = 0.02 * cv2.arcLength(mejor_contorno, True)
        aprox = cv2.approxPolyDP(mejor_contorno, epsilon, True)

        for punto in aprox:
            cv2.circle(img_mejor, tuple(punto[0]), 10, (0, 0, 255), -1)

        cv2.imwrite('debug_deteccion/09_mejor_contorno.jpg', img_mejor)
        print(f"\n✓ MEJOR CONTORNO DETECTADO (Score: {mejor_score}/100)")
    else:
        print("\n❌ No se detectó ningún contorno adecuado")

    print("\n" + "="*60)
    print("✓ Imágenes de debug guardadas en: debug_deteccion/")
    print("="*60)
    print("\nRevisa las imágenes en orden para entender el proceso:")
    print("  01_original.jpg")
    print("  02_gris.jpg")
    print("  03_blur.jpg")
    print("  04_bordes.jpg")
    print("  05_bordes_dilatados.jpg")
    print("  06_bordes_procesados.jpg")
    print("  07_todos_contornos.jpg")
    print("  08_top5_contornos.jpg")
    print("  09_mejor_contorno.jpg")


if __name__ == '__main__':
    print("="*60)
    print("TEST DE DETECCIÓN DE CONTORNO")
    print("="*60)
    print()

    ruta = input("Ingresa la ruta de la imagen: ").strip().strip('"')

    if not os.path.exists(ruta):
        print(f"\n❌ Error: No existe el archivo {ruta}")
    else:
        print()
        visualizar_deteccion(ruta)
