# John Fredy Beltran cuellar  
# Date: 10/02/2025  
# goal: relizar el proyecto de EDA (Exploratory Data Analysis)

##**EDA**



# step 0
from utils import db_connect
engine = db_connect()
import logging
import pandas as pd
import seaborn as sns
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split # particionar de manera aleatoria el dataset
logger = logging.getLogger() # crea una vitacora para registrar los errores y pasos buenos, desde donde estoy parado
logger.setLevel(logging.INFO) # .info quiere decir que guardara bueno y malo

# step 1 load data
url = "https://raw.githubusercontent.com/pjournal/boun01g-data-mine-r-s/gh-pages/Assignment/AB_NYC_2019.csv"
df_raw = pd.read_csv(url)
df_raw.info()

df_raw.sample(10)

# step 2 baking
df_baking = df_raw.copy()
# Eliminar duplicados
df_baking = df_baking.drop_duplicates()

# Rellenar nulos en reviews_per_month con 0
df_baking["reviews_per_month"] = df_baking["reviews_per_month"].fillna(0)

# Quitar outliers de precio (ejemplo: > 5000 dólares por noche)
df_baking = df_baking[df_baking["price"] <= 5000]

# Quitar outliers en minimum_nights (ejemplo: > 365 días no tiene sentido)
df_baking = df_baking[df_baking["minimum_nights"] <= 365]

print("Dimensiones después de limpieza:", df_baking.shape)
df_baking.head()

# step 3 EDA
df = df_baking.copy()
df_train, df_test = train_test_split(df, test_size=0.1, random_state=2025)
df_train = df_train.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)
df_train.head(5)

df_train.describe().T

df_train.hist()
plt.tight_layout()
plt.show()

# analisis bivariado ver como se comporta una variable frente a la otra
sns.pairplot(df_train, diag_kind="kde", corner=True)
plt.show()

# Distribución de listings por borough
plt.figure(figsize=(8,5))
sns.countplot(x="neighbourhood_group", data=df)
plt.title("Número de listings por borough")
plt.show()

# Distribución por tipo de habitación
plt.figure(figsize=(8,5))
sns.countplot(x="room_type", data=df)
plt.title("Número de listings por tipo de habitación")
plt.show()

# Boxplot precios por borough
plt.figure(figsize=(8,5))
sns.boxplot(x="neighbourhood_group", y="price", data=df)
plt.ylim(0, 500)  # limitar eje Y para ver mejor
plt.title("Precios por borough (filtrado hasta $500)")
plt.show()

# Correlaciones numéricas
num_cols = ["price","minimum_nights","number_of_reviews","reviews_per_month","availability_365"]
plt.figure(figsize=(8,5))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlación entre variables numéricas")
plt.show()

##**concluciones**

#- Manhattan y Brooklyn concentran la mayoría de listings.

#- La mayoría de alojamientos son Entire home/apartment o Private room.

#- Hay outliers extremos en precios (> $5000 por noche).

#- La variable minimum_nights también tiene valores atípicos (ejemplo: 100, 365 días).

#- Precio no está fuertemente correlacionado con número de reviews.
 

