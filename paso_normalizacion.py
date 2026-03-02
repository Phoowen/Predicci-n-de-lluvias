import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Cargar el dataset que ya tiene todos los estados
df = pd.read_csv('dataset_final_para_modelos.csv')

# 2. Seleccionar solo las columnas numéricas que el modelo va a "leer"
# Nota: No normalizamos el 'target_lluvia' ni las fechas
features_a_normalizar = [
    'PRECIP', 'TMAX', 'TMIN', 'radiacion', 
    'pm25', 'lluvia_ayer', 'tmax_ayer', 
    'pm_media_estado', 'radiacion_lag1'
]

# 3. Crear el normalizador
scaler = StandardScaler()

# 4. Aplicar la normalización
df_normalizado = df.copy()
df_normalizado[features_a_normalizar] = scaler.fit_transform(df[features_a_normalizar])

# 5. Guardar el dataset listo para la Inteligencia Artificial
df_normalizado.to_csv('dataset_listo_ia.csv', index=False)

print("--- ¡ÉXITO! ---")
print("Tus datos ahora están en la misma escala (Normalizados).")
print("Ejemplo de los primeros datos normalizados:")
print(df_normalizado[features_a_normalizar].head())