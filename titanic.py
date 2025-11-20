# titanic_analysis_professional.py
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import os

# Crear carpeta para guardar gráficos
os.makedirs("graficos", exist_ok=True)

# 1️⃣ Cargar dataset
df = sns.load_dataset('titanic')

# 2️⃣ Exploración básica
print("=== Primeras filas ===")
print(df.head(), "\n")

print("=== Información del dataset ===")
print(df.info(), "\n")

print("=== Estadísticas descriptivas ===")
print(df.describe(), "\n")

print("=== Valores nulos por columna ===")
print(df.isnull().sum(), "\n")

# 3️⃣ Limpieza de datos
df['age'] = df['age'].fillna(df['age'].mean())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['deck'] = df['deck'].cat.add_categories('Unknown').fillna('Unknown')
df['embark_town'] = df['embark_town'].fillna(df['embark_town'].mode()[0])
df = df.dropna()

print("=== Valores nulos después de limpieza ===")
print(df.isnull().sum(), "\n")

# 4️⃣ Análisis básico
print("=== Conteo de supervivientes ===")
print(df['survived'].value_counts(), "\n")

print("=== Promedio de edad por clase ===")
print(df.groupby('pclass')['age'].mean(), "\n")

print("=== Promedio de tarifa por clase ===")
print(df.groupby('pclass')['fare'].mean(), "\n")

# 5️⃣ Visualizaciones básicas

# Histograma de edades
plt.figure(figsize=(8,5))
sns.histplot(df['age'], bins=20, kde=True)
plt.title("Distribución de edades")
plt.xlabel("Edad")
plt.ylabel("Cantidad")
plt.savefig("graficos/distribucion_edades.png")
plt.show()

# Supervivientes por género
plt.figure(figsize=(6,4))
sns.countplot(x='sex', hue='survived', data=df)
plt.title("Supervivientes por género")
plt.savefig("graficos/supervivencia_genero.png")
plt.show()

# Supervivientes por clase
plt.figure(figsize=(6,4))
sns.countplot(x='pclass', hue='survived', data=df)
plt.title("Supervivientes por clase")
plt.savefig("graficos/supervivencia_clase.png")
plt.show()

# 6️⃣ Visualizaciones avanzadas

# Supervivencia por género y clase
plt.figure(figsize=(8,5))
sns.barplot(x='pclass', y='survived', hue='sex', data=df, errorbar=None)
plt.title("Tasa de supervivencia por clase y género")
plt.ylabel("Supervivencia promedio")
plt.savefig("graficos/tasa_supervivencia_clase_genero.png")
plt.show()

# Supervivencia por edad
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='age', hue='survived', multiple='stack', bins=20)
plt.title("Supervivientes por edad")
plt.xlabel("Edad")
plt.savefig("graficos/supervivencia_por_edad.png")
plt.show()

# Edad y clase vs supervivencia
plt.figure(figsize=(8,5))
sns.boxplot(x='pclass', y='age', hue='survived', data=df)
plt.title("Distribución de edades por clase y supervivencia")
plt.savefig("graficos/edad_clase_supervivencia.png")
plt.show()

# 7️⃣ Matriz de correlación segura

df_numeric = df.copy()

# Codificar variables categóricas
df_numeric['sex'] = df_numeric['sex'].map({'male':0, 'female':1})
df_numeric['embarked'] = df_numeric['embarked'].map({'C':0, 'Q':1, 'S':2})
df_numeric['class'] = df_numeric['class'].map({'First':1, 'Second':2, 'Third':3})
df_numeric['who'] = df_numeric['who'].map({'man':0, 'woman':1, 'child':2})
df_numeric['adult_male'] = df_numeric['adult_male'].astype(int)
df_numeric['alive'] = df_numeric['alive'].map({'no':0, 'yes':1})
df_numeric['alone'] = df_numeric['alone'].astype(int)
df_numeric['deck'] = df_numeric['deck'].cat.codes

plt.figure(figsize=(10,8))
sns.heatmap(df_numeric.select_dtypes(include='number').corr(), annot=True, cmap='coolwarm')
plt.title("Matriz de correlación con variables codificadas")
plt.savefig("graficos/matriz_correlacion.png")
plt.show()

# 8️⃣ Conclusiones rápidas
print("\n=== Conclusiones rápidas ===")
print("- Las mujeres tenían mayor probabilidad de sobrevivir.")
print("- Los pasajeros de primera clase tenían mayor supervivencia.")
print("- Los niños tenían más probabilidades de sobrevivir que los adultos.")
print("- La tarifa pagada y la clase están correlacionadas con la supervivencia.")
