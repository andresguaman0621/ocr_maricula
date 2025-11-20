"""
Script rápido para probar EasyOCR con las celdas ya segmentadas
Compara la calidad de extracción con el nuevo sistema
"""

# ¿Para qué sirve? Para probar EasyOCR en las celdas que ya generaste con test_coordenadas.py.

#   ¿Qué hace?
#   1. Lee todas las imágenes de debug_celdas/ (las que generó test_coordenadas.py)
#   2. Ejecuta OCR en cada una
#   3. Muestra el texto extraído
#   4. Hace un resumen al final

import cv2
import os
from ocr_processor import extraer_texto, get_ocr_reader

def probar_celdas_debug():
    """
    Lee las celdas guardadas en debug_celdas y extrae el texto
    """
    print("="*80)
    print("PRUEBA DE EASYOCR CON CELDAS SEGMENTADAS")
    print("="*80)
    print()

    # Inicializar EasyOCR (esto puede tomar unos segundos la primera vez)
    print("Inicializando EasyOCR...")
    get_ocr_reader()
    print("✓ EasyOCR listo\n")

    # Directorio de debug
    debug_dir = 'debug_celdas'

    if not os.path.exists(debug_dir):
        print(f"❌ No existe el directorio {debug_dir}")
        print("Primero ejecuta test_coordenadas.py para generar las celdas")
        return

    # Buscar todas las imágenes de campos (ignora las especiales como 00_original.jpg)
    archivos = [f for f in os.listdir(debug_dir)
                if f.endswith('.jpg') and f[0:2].isdigit() and int(f[0:2]) >= 2]
    archivos.sort()

    if not archivos:
        print(f"❌ No se encontraron celdas en {debug_dir}")
        return

    print(f"Encontradas {len(archivos)} celdas para procesar\n")
    print("="*80)

    resultados = []

    for archivo in archivos:
        ruta = os.path.join(debug_dir, archivo)

        # Extraer el nombre del campo del archivo
        # Formato: 02_placa_actual.jpg
        partes = archivo.replace('.jpg', '').split('_', 1)
        nombre_campo = partes[1] if len(partes) > 1 else archivo

        # Leer imagen
        celda = cv2.imread(ruta)
        if celda is None:
            print(f"❌ Error leyendo {archivo}")
            continue

        # Extraer texto
        print(f"\n{nombre_campo.upper().replace('_', ' ')}")
        print(f"  Archivo: {archivo}")
        print(f"  Procesando...", end=' ')

        texto = extraer_texto(celda)

        print(f"✓")
        print(f"  Texto extraído: '{texto}'")

        resultados.append({
            'campo': nombre_campo,
            'texto': texto
        })

    # Resumen final
    print("\n" + "="*80)
    print("RESUMEN DE EXTRACCIÓN")
    print("="*80)

    for r in resultados:
        print(f"{r['campo']:20s} → '{r['texto']}'")

    print("\n✓ Proceso completado")
    print("\nSi los resultados son buenos, el sistema está listo para usar.")


if __name__ == '__main__':
    probar_celdas_debug()
