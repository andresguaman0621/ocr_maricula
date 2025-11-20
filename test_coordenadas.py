"""
Script de prueba para verificar las coordenadas de extracción de campos
Guarda imágenes de cada celda para debug
"""

#   1. Tomas una foto de una tarjeta
#   2. Detecta y endereza la tarjeta
#   3. Recorta cada campo (placa, marca, modelo, etc.)
#   4. Guarda imágenes en debug_celdas/:
#     - 00_original.jpg → Foto original
#     - 00_tarjeta_completa.jpg → Tarjeta enderezada 1200x800px
#     - 01_tarjeta_con_rectangulos.jpg → Tarjeta con rectángulos rojos mostrando dónde se recorta cada campo
#     - 02_placa_actual.jpg → Recorte de la placa
#     - 03_vin.jpg → Recorte del VIN
#     - 04_marca.jpg → Recorte de la marca
#     - ... etc
#   5. Ejecuta OCR en cada campo y muestra resultados

import cv2
import numpy as np
from ocr_processor import detectar_tarjeta, CAMPOS, extraer_texto
import os

def probar_con_imagen(ruta_imagen):
    """
    Prueba el procesamiento con una imagen específica
    Guarda las celdas extraídas para verificación visual
    """
    # Crear carpeta para guardar resultados
    os.makedirs('debug_celdas', exist_ok=True)

    # Leer imagen
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        print(f"Error: No se pudo leer la imagen en {ruta_imagen}")
        return

    print("Imagen cargada correctamente")
    print(f"Dimensiones originales: {imagen.shape}")

    # Guardar imagen original
    cv2.imwrite('debug_celdas/00_original.jpg', imagen)
    print("✓ Imagen original guardada")

    # Detectar y normalizar tarjeta
    print("\nDetectando contorno de la tarjeta...")
    tarjeta_plana = detectar_tarjeta(imagen)
    print(f"Tarjeta normalizada a: {tarjeta_plana.shape}")

    # Guardar tarjeta completa procesada
    cv2.imwrite('debug_celdas/00_tarjeta_completa.jpg', tarjeta_plana)
    print("✓ Tarjeta completa guardada en: debug_celdas/00_tarjeta_completa.jpg")

    # Dibujar rectángulos sobre todos los campos
    tarjeta_con_rectangulos = tarjeta_plana.copy()
    for nombre_campo, (x1, y1, x2, y2) in CAMPOS.items():
        cv2.rectangle(tarjeta_con_rectangulos, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(tarjeta_con_rectangulos, nombre_campo, (x1, y1-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    cv2.imwrite('debug_celdas/01_tarjeta_con_rectangulos.jpg', tarjeta_con_rectangulos)
    print("✓ Tarjeta con rectángulos guardada en: debug_celdas/01_tarjeta_con_rectangulos.jpg")

    # Procesar cada campo
    print("\n" + "="*80)
    print("EXTRACCIÓN DE CAMPOS")
    print("="*80)

    contador = 2
    resultados = {}

    for nombre_campo, (x1, y1, x2, y2) in CAMPOS.items():
        # Extraer celda
        celda = tarjeta_plana[y1:y2, x1:x2]

        # Guardar celda original (para verificación visual)
        archivo_celda = f'debug_celdas/{contador:02d}_{nombre_campo}.jpg'
        cv2.imwrite(archivo_celda, celda)

        # Extraer texto
        texto = extraer_texto(celda)

        resultados[nombre_campo] = texto

        print(f"\n{nombre_campo.upper()}")
        print(f"  Coordenadas: ({x1}, {y1}) → ({x2}, {y2})")
        print(f"  Dimensiones: {celda.shape[1]}x{celda.shape[0]} px")
        print(f"  Texto extraído: '{texto}'")
        print(f"  Archivo: {archivo_celda}")

        contador += 1

    print("\n" + "="*80)
    print("RESUMEN DE RESULTADOS")
    print("="*80)

    print(f"\nPlaca Actual: {resultados.get('placa_actual', '')}")
    print(f"Año: {resultados.get('anio', '')}")
    print(f"Marca: {resultados.get('marca', '')}")
    print(f"Modelo: {resultados.get('modelo', '')}")
    print(f"VIN: {resultados.get('vin', '')}")
    print(f"Color 1: {resultados.get('color1', '')}")
    print(f"Color 2: {resultados.get('color2', '')}")
    
    

    print("\n✓ Todas las celdas guardadas en la carpeta 'debug_celdas'")
    print("  Revisa las imágenes para verificar que las coordenadas sean correctas")


if __name__ == '__main__':
    print("="*80)
    print("TEST DE COORDENADAS - MATRÍCULA ECUATORIANA")
    print("="*80)
    print()

    # Solicitar ruta de imagen
    ruta = input("Ingresa la ruta de la imagen de la matrícula: ").strip().strip('"')

    if not os.path.exists(ruta):
        print(f"\n❌ Error: No existe el archivo {ruta}")
    else:
        print()
        probar_con_imagen(ruta)
