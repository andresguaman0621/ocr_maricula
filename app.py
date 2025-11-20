from flask import Flask, render_template, request, jsonify, redirect, url_for
import sqlite3
import base64
import io
from datetime import datetime
from ocr_processor import procesar_tarjeta_matricula

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Inicializar base de datos
def init_db():
    conn = sqlite3.connect('amabacar.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS vehiculos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            placa_actual TEXT NOT NULL,
            anio INTEGER,
            marca TEXT,
            modelo TEXT,
            color1 TEXT,
            color2 TEXT,
            combustible TEXT,
            clase_vehiculo TEXT,
            tipo_vehiculo TEXT,
            vin TEXT,
            motor TEXT,
            fecha_registro DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

# Inicializar DB al arrancar
init_db()

@app.route('/')
def index():
    """Página principal con la cámara"""
    return render_template('index.html')

@app.route('/procesar', methods=['POST'])
def procesar():
    """Recibe la imagen, procesa con OCR y devuelve datos"""
    try:
        # Obtener imagen del POST
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No se recibió imagen'}), 400

        # Decodificar imagen base64
        image_data = data['image'].split(',')[1]  # Remover "data:image/png;base64,"
        image_bytes = base64.b64decode(image_data)

        # Procesar con OCR
        datos_extraidos = procesar_tarjeta_matricula(image_bytes)

        if datos_extraidos.get('error'):
            return jsonify({'error': datos_extraidos['error']}), 400

        return jsonify({
            'success': True,
            'datos': datos_extraidos
        })

    except Exception as e:
        return jsonify({'error': f'Error al procesar: {str(e)}'}), 500

@app.route('/formulario', methods=['GET'])
def formulario():
    """Muestra formulario con datos pre-rellenados"""
    # Recibir datos por query params
    placa = request.args.get('placa', '')
    anio = request.args.get('anio', '')
    marca = request.args.get('marca', '')
    modelo = request.args.get('modelo', '')
    color1 = request.args.get('color1', '')
    color2 = request.args.get('color2', '')
    combustible = request.args.get('combustible', '')
    clase = request.args.get('clase', '')
    tipo = request.args.get('tipo', '')
    vin = request.args.get('vin', '')
    motor = request.args.get('motor', '')

    return render_template('formulario.html',
                         placa=placa, anio=anio, marca=marca, modelo=modelo,
                         color1=color1, color2=color2, combustible=combustible,
                         clase=clase, tipo=tipo, vin=vin, motor=motor)

@app.route('/guardar', methods=['POST'])
def guardar():
    """Guarda los datos del vehículo en la base de datos"""
    try:
        placa = request.form.get('placa', '').strip().upper()
        anio = request.form.get('anio', '').strip()
        marca = request.form.get('marca', '').strip().upper()
        modelo = request.form.get('modelo', '').strip().upper()
        color1 = request.form.get('color1', '').strip().upper()
        color2 = request.form.get('color2', '').strip().upper()
        combustible = request.form.get('combustible', '').strip().upper()
        clase = request.form.get('clase', '').strip().upper()
        tipo = request.form.get('tipo', '').strip().upper()
        vin = request.form.get('vin', '').strip().upper()
        motor = request.form.get('motor', '').strip().upper()

        # Validar placa obligatoria
        if not placa:
            return render_template('formulario.html',
                                 error='La placa es obligatoria',
                                 placa=placa, anio=anio, marca=marca, modelo=modelo,
                                 color1=color1, color2=color2, combustible=combustible,
                                 clase=clase, tipo=tipo, vin=vin, motor=motor)

        # Guardar en base de datos
        conn = sqlite3.connect('amabacar.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO vehiculos
            (placa_actual, anio, marca, modelo, color1, color2,
             combustible, clase_vehiculo, tipo_vehiculo, vin, motor)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (placa, anio or None, marca, modelo, color1, color2,
              combustible, clase, tipo, vin, motor))
        conn.commit()
        conn.close()

        return redirect(url_for('vehiculos'))

    except Exception as e:
        return render_template('formulario.html',
                             error=f'Error al guardar: {str(e)}',
                             placa=request.form.get('placa', ''),
                             anio=request.form.get('anio', ''),
                             marca=request.form.get('marca', ''),
                             modelo=request.form.get('modelo', ''),
                             color1=request.form.get('color1', ''),
                             color2=request.form.get('color2', ''),
                             combustible=request.form.get('combustible', ''),
                             clase=request.form.get('clase', ''),
                             tipo=request.form.get('tipo', ''),
                             vin=request.form.get('vin', ''),
                             motor=request.form.get('motor', ''))

@app.route('/vehiculos')
def vehiculos():
    """Lista todos los vehículos registrados"""
    conn = sqlite3.connect('amabacar.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute('SELECT * FROM vehiculos ORDER BY fecha_registro DESC')
    vehiculos = c.fetchall()
    conn.close()

    return render_template('vehiculos.html', vehiculos=vehiculos)

@app.route('/eliminar/<int:id>', methods=['POST'])
def eliminar(id):
    """Elimina un vehículo por ID"""
    try:
        conn = sqlite3.connect('amabacar.db')
        c = conn.cursor()
        c.execute('DELETE FROM vehiculos WHERE id = ?', (id,))
        conn.commit()
        conn.close()
        return redirect(url_for('vehiculos'))
    except Exception as e:
        return f'Error al eliminar: {str(e)}', 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
