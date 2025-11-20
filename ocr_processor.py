import cv2
import numpy as np
import easyocr
import re

# Inicializar EasyOCR reader (solo una vez para mejor rendimiento)
# Usamos inglés y español para mejor detección
reader = None

def get_ocr_reader():
    """Lazy loading del reader de EasyOCR"""
    global reader
    if reader is None:
        reader = easyocr.Reader(['en', 'es'], gpu=False)
    return reader

# Dimensiones estándar de la tarjeta normalizada (proporción similar a la real)
TARJETA_ANCHO = 1200
TARJETA_ALTO = 800

# Coordenadas aproximadas de los campos en la tarjeta normalizada (x1, y1, x2, y2)
# Basadas en la estructura de la matrícula ecuatoriana del DMQ
# La tarjeta se divide en filas y columnas
# Y los valores están en la parte INFERIOR de cada celda (debajo de la etiqueta)

# Márgenes y estructura
MARGEN_IZQ = 90
MARGEN_SUP = 280  # Después del encabezado con el número 3531454
ALTURA_FILA = 70
ANCHO_COL1 = 310
ANCHO_COL2 = 320
ANCHO_COL3 = 240
ANCHO_COL3_SMALL = 165

# Definir coordenadas para cada campo (x1, y1, x2, y2)
# Solo extraemos los campos esenciales
CAMPOS = {
    'placa_actual': (MARGEN_IZQ, MARGEN_SUP - 10, MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA + 10),
    'vin': (MARGEN_IZQ, MARGEN_SUP + ALTURA_FILA + 15, MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA * 2),
    'marca': (MARGEN_IZQ, MARGEN_SUP + ALTURA_FILA * 2 + 10, MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA * 3 - 5),
    'modelo': (MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA * 2 + 10, MARGEN_IZQ + ANCHO_COL1 + ANCHO_COL2 + 25, MARGEN_SUP + ALTURA_FILA * 3),
    'anio_modelo': (MARGEN_IZQ + ANCHO_COL1 + ANCHO_COL2 + ANCHO_COL3_SMALL + 50, MARGEN_SUP + ALTURA_FILA * 2 + 10, MARGEN_IZQ + ANCHO_COL1 + ANCHO_COL2 + ANCHO_COL3 + 150, MARGEN_SUP + ALTURA_FILA * 3),
    'color1': (MARGEN_IZQ, MARGEN_SUP + ALTURA_FILA * 5 - 10, MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA * 6 - 10),
    'color2': (MARGEN_IZQ + ANCHO_COL1, MARGEN_SUP + ALTURA_FILA * 5 - 10, MARGEN_IZQ + ANCHO_COL1 + ANCHO_COL2, MARGEN_SUP + ALTURA_FILA * 6 - 10),
}


def detectar_tarjeta(imagen):
    """
    Detecta el contorno de la tarjeta en la imagen y aplica transformación de perspectiva
    Estrategia mejorada para tarjetas con borde negro
    """
    h_original, w_original = imagen.shape[:2]

    # Convertir a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

    # Aplicar blur para reducir ruido
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    # Intentar múltiples estrategias de detección
    tarjeta_contorno = None

    # ESTRATEGIA 1: Detección de bordes con Canny más agresivo
    bordes = cv2.Canny(gris, 30, 100)

    # Dilatar bordes para cerrar gaps
    kernel = np.ones((3, 3), np.uint8)
    bordes = cv2.dilate(bordes, kernel, iterations=2)
    bordes = cv2.erode(bordes, kernel, iterations=1)

    # Buscar contornos
    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contornos) > 0:
        # Ordenar contornos por área (el más grande primero)
        contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:10]

        for contorno in contornos:
            area = cv2.contourArea(contorno)
            perimetro = cv2.arcLength(contorno, True)

            # Calcular el porcentaje del área de la imagen que ocupa
            porcentaje_area = (area / (h_original * w_original)) * 100

            # Aproximar el contorno a un polígono
            epsilon = 0.02 * perimetro
            aproximacion = cv2.approxPolyDP(contorno, epsilon, True)

            # Buscar contornos rectangulares que ocupen al menos 20% de la imagen
            if len(aproximacion) == 4 and porcentaje_area > 20:
                # Verificar que el contorno sea aproximadamente rectangular
                # (ángulos cercanos a 90 grados)
                x, y, w, h = cv2.boundingRect(aproximacion)
                aspect_ratio = float(w) / h

                # La matrícula es horizontal, aproximadamente 1.4:1 a 1.6:1
                if 1.3 <= aspect_ratio <= 1.8:
                    tarjeta_contorno = aproximacion
                    break

    # ESTRATEGIA 2: Si no se encontró, buscar contornos con menos restricción
    if tarjeta_contorno is None:
        for contorno in contornos[:5]:
            area = cv2.contourArea(contorno)
            perimetro = cv2.arcLength(contorno, True)
            porcentaje_area = (area / (h_original * w_original)) * 100

            # Relajar restricciones
            epsilon = 0.03 * perimetro
            aproximacion = cv2.approxPolyDP(contorno, epsilon, True)

            if 4 <= len(aproximacion) <= 6 and porcentaje_area > 15:
                # Si tiene más de 4 puntos, tomar los 4 más externos
                if len(aproximacion) > 4:
                    # Usar bounding rect y convertirlo en 4 puntos
                    x, y, w, h = cv2.boundingRect(aproximacion)
                    aproximacion = np.array([
                        [[x, y]],
                        [[x + w, y]],
                        [[x + w, y + h]],
                        [[x, y + h]]
                    ], dtype=np.int32)

                tarjeta_contorno = aproximacion
                break

    # ESTRATEGIA 3: Threshold + contornos
    if tarjeta_contorno is None:
        # Aplicar threshold binario
        _, thresh = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invertir si es necesario (la tarjeta debe ser blanca)
        if np.mean(thresh) < 127:
            thresh = cv2.bitwise_not(thresh)

        # Buscar contornos en la imagen binarizada
        contornos_thresh, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contornos_thresh) > 0:
            contornos_thresh = sorted(contornos_thresh, key=cv2.contourArea, reverse=True)[:5]

            for contorno in contornos_thresh:
                area = cv2.contourArea(contorno)
                porcentaje_area = (area / (h_original * w_original)) * 100

                if porcentaje_area > 15:
                    perimetro = cv2.arcLength(contorno, True)
                    aproximacion = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)

                    if len(aproximacion) >= 4:
                        if len(aproximacion) > 4:
                            x, y, w, h = cv2.boundingRect(aproximacion)
                            aproximacion = np.array([
                                [[x, y]],
                                [[x + w, y]],
                                [[x + w, y + h]],
                                [[x, y + h]]
                            ], dtype=np.int32)

                        tarjeta_contorno = aproximacion
                        break

    # Si después de todo no se detectó, usar toda la imagen
    if tarjeta_contorno is None:
        print("Advertencia: No se detectó el contorno de la tarjeta, usando imagen completa")
        tarjeta_contorno = np.array([
            [[0, 0]],
            [[w_original, 0]],
            [[w_original, h_original]],
            [[0, h_original]]
        ], dtype=np.float32)

    # Ordenar puntos: arriba-izq, arriba-der, abajo-der, abajo-izq
    puntos = ordenar_puntos(tarjeta_contorno.reshape(4, 2))

    # Puntos destino (tarjeta normalizada)
    destino = np.array([
        [0, 0],
        [TARJETA_ANCHO, 0],
        [TARJETA_ANCHO, TARJETA_ALTO],
        [0, TARJETA_ALTO]
    ], dtype=np.float32)

    # Aplicar transformación de perspectiva
    matriz = cv2.getPerspectiveTransform(puntos, destino)
    tarjeta_plana = cv2.warpPerspective(imagen, matriz, (TARJETA_ANCHO, TARJETA_ALTO))

    return tarjeta_plana


def ordenar_puntos(pts):
    """
    Ordena los puntos en el orden: arriba-izq, arriba-der, abajo-der, abajo-izq
    """
    rect = np.zeros((4, 2), dtype=np.float32)

    # Suma y diferencia de coordenadas
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]      # Arriba-izq tiene la suma más pequeña
    rect[2] = pts[np.argmax(s)]      # Abajo-der tiene la suma más grande
    rect[1] = pts[np.argmin(diff)]   # Arriba-der tiene la diferencia más pequeña
    rect[3] = pts[np.argmax(diff)]   # Abajo-izq tiene la diferencia más grande

    return rect


def extraer_texto(celda_img):
    """
    Extrae texto de una celda usando EasyOCR
    """
    ocr = get_ocr_reader()

    # Convertir a escala de grises si es necesario
    if len(celda_img.shape) == 3:
        gris = cv2.cvtColor(celda_img, cv2.COLOR_BGR2GRAY)
    else:
        gris = celda_img

    # EasyOCR funciona mejor con imágenes más grandes
    h, w = gris.shape[:2]
    escala = 3
    gris_escalado = cv2.resize(gris, (w * escala, h * escala), interpolation=cv2.INTER_CUBIC)

    # Aumentar contraste levemente
    gris_escalado = cv2.convertScaleAbs(gris_escalado, alpha=1.3, beta=5)

    try:
        # EasyOCR retorna lista de (bbox, texto, confianza)
        resultados = ocr.readtext(gris_escalado, detail=1, paragraph=False)

        if not resultados:
            return ""

        # Concatenar todos los textos encontrados
        textos = [texto for (bbox, texto, conf) in resultados if conf > 0.1]
        texto_completo = ' '.join(textos)

        # Limpiar y retornar
        return limpiar_texto(texto_completo)

    except Exception as e:
        print(f"Error en EasyOCR: {e}")
        return ""


def limpiar_texto(texto):
    """
    Limpia y normaliza el texto extraído - MÍNIMO procesamiento
    """
    texto = texto.strip().upper()

    # Normalizar espacios múltiples
    texto = re.sub(r'\s+', ' ', texto)

    # Solo limpiezas básicas
    texto = texto.replace('|', 'I')
    texto = texto.strip()

    return texto


def validar_placa(placa):
    """
    Asegura formato de placa con guión: ABC-1234
    """
    placa = placa.strip().upper()
    # Si no tiene guión y tiene el formato correcto, agregarlo
    if '-' not in placa and len(placa) >= 6:
        placa = placa[:3] + '-' + placa[3:]
    return placa


def procesar_tarjeta_matricula(image_bytes):
    """
    Función principal que procesa la imagen de la tarjeta y extrae todos los datos
    """
    try:
        # Convertir bytes a imagen OpenCV
        nparr = np.frombuffer(image_bytes, np.uint8)
        imagen = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if imagen is None:
            return {'error': 'No se pudo leer la imagen'}

        # Detectar y normalizar tarjeta
        tarjeta_plana = detectar_tarjeta(imagen)

        # Extraer datos de cada campo - SIN validaciones, solo extracción pura
        datos = {}

        # PLACA ACTUAL
        x1, y1, x2, y2 = CAMPOS['placa_actual']
        celda = tarjeta_plana[y1:y2, x1:x2]
        placa = extraer_texto(celda)
        datos['placa_actual'] = validar_placa(placa)

        # VIN (Número de Chasis)
        x1, y1, x2, y2 = CAMPOS['vin']
        celda = tarjeta_plana[y1:y2, x1:x2]
        datos['vin'] = extraer_texto(celda)

        # MARCA
        x1, y1, x2, y2 = CAMPOS['marca']
        celda = tarjeta_plana[y1:y2, x1:x2]
        datos['marca'] = extraer_texto(celda)

        # MODELO
        x1, y1, x2, y2 = CAMPOS['modelo']
        celda = tarjeta_plana[y1:y2, x1:x2]
        datos['modelo'] = extraer_texto(celda)

        # AÑO MODELO
        x1, y1, x2, y2 = CAMPOS['anio_modelo']
        celda = tarjeta_plana[y1:y2, x1:x2]
        datos['anio'] = extraer_texto(celda)

        # COLOR 1
        x1, y1, x2, y2 = CAMPOS['color1']
        celda = tarjeta_plana[y1:y2, x1:x2]
        datos['color1'] = extraer_texto(celda)

        # COLOR 2
        x1, y1, x2, y2 = CAMPOS['color2']
        celda = tarjeta_plana[y1:x2, x1:x2]
        datos['color2'] = extraer_texto(celda)

        # Campos vacíos para mantener compatibilidad con la BD
        datos['combustible'] = ''
        datos['clase'] = ''
        datos['tipo'] = ''
        datos['motor'] = ''

        return datos

    except Exception as e:
        import traceback
        return {'error': f'Error en el procesamiento: {str(e)}\n{traceback.format_exc()}'}
