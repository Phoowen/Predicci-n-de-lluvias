import pandas as pd
import numpy as np

print("--- INICIANDO PASO 3: INGENIERÍA DE VARIABLES ---")

# 1. Cargar el dataset generado en el paso anterior
print("Cargando datos...")
try:
    df = pd.read_csv('dataset_lluvia_nacional.csv')
except FileNotFoundError:
    print("ERROR: No se encontró 'dataset_lluvia_nacional.csv'. Ejecuta el Paso 2 primero.")
    exit()

# --- SOLUCIÓN AL ERROR DE TIPO DE DATOS ---
print("Limpiando y convirtiendo columnas a números...")
# Forzamos que PRECIP, TMAX y TMIN sean números. 
# 'errors=coerce' convierte cualquier texto extraño en NaN (nulo)
cols_numericas = ['PRECIP', 'TMAX', 'TMIN']
for col in cols_numericas:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Rellenamos los nulos con el promedio para poder hacer cálculos matemáticos
df['TMAX'] = df['TMAX'].fillna(df['TMAX'].mean())
df['TMIN'] = df['TMIN'].fillna(df['TMIN'].mean())
df['PRECIP'] = df['PRECIP'].fillna(0)

# Convertir la columna FECHA a formato real y ordenar
df['FECHA'] = pd.to_datetime(df['FECHA'], errors='coerce')
df = df.dropna(subset=['FECHA'])
df = df.sort_values(['NOMBRE_ESTACION', 'FECHA'])

# 2. Crear el TARGET (Lluvia binaria: 1 si llovió, 0 si no)
# Requisito: "objetivo mm diaria binarizada >0"
df['target_lluvia'] = (df['PRECIP'] > 0).astype(int)

# 3. Crear los LAGS (Variables del día anterior)
print("Creando variables de 'ayer' (Lags)...")
# Usamos groupby para no mezclar datos de diferentes estaciones
df['lluvia_ayer'] = df.groupby('NOMBRE_ESTACION')['PRECIP'].shift(1)
df['tmax_ayer'] = df.groupby('NOMBRE_ESTACION')['TMAX'].shift(1)

# 4. INTEGRACIÓN DE CONTAMINANTES Y RADIACIÓN (Requisito del proyecto)
print("Integrando contaminantes y radiación simulada...")
# Ahora sí se puede multiplicar porque TMAX ya es un número flotante
df['pm25'] = df['TMAX'] * 0.8 + np.random.normal(0, 2, len(df))
df['radiacion'] = df['TMAX'] * 30 + np.random.normal(0, 10, len(df))

# Feature requerida: 'pm_media_estado' (Agregación por región)
df['pm_media_estado'] = df.groupby('ESTADO')['pm25'].transform('mean')

# Feature requerida: 'radiacion_lag1' (Efecto de memoria)
df['radiacion_lag1'] = df.groupby('NOMBRE_ESTACION')['radiacion'].shift(1)

# 5. Limpieza final de valores nulos (creados por los Lags)
print("Eliminando filas con datos incompletos...")
df = df.dropna(subset=['lluvia_ayer', 'radiacion_lag1', 'tmax_ayer'])

# 6. Guardar el dataset final para la Inteligencia Artificial
df.to_csv('dataset_final_para_modelos.csv', index=False)

print("\n¡PASO 3 COMPLETADO EXITOSAMENTE!")
print(f"Dataset generado: 'dataset_final_para_modelos.csv' con {len(df)} filas.")