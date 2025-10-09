# Configuración de parámetros del problema
n_colors = 5  # número de colores posibles
n_bags = 3    # número de bolsas
n_trials = 20 # número de extracciones de cada bolsa

from bayespy import nodes
import numpy as np
from bayespy.inference import VB
import bayespy.plot as bpplt

# GENERACIÓN DE DATOS SINTÉTICOS 

# Crear distribuciones de probabilidad para los colores en cada bolsa
# Dirichlet con parámetros 0.5 para crear distribuciones uniformes inicialmente
p_colors = nodes.Dirichlet(n_colors * [0.5], plates=(n_bags,)).random()

# Visualizar las distribuciones originales usando diagrama de Hinton
bpplt.hinton(p_colors)
bpplt.pyplot.title("Distribuciones de probabilidad originales de colores en las bolsas")
bpplt.pyplot.show()

# Generar datos siguiendo las distribuciones
# Multinomial simula las extracciones de cada bolsa
marbles = nodes.Multinomial(n_trials, p_colors).random()
print("Datos generados:")
print(marbles)

# INFERENCIA BAYESIANA VARIACIONAL

# Crear variables latentes (parámetros a aprender)
# theta representa las distribuciones de colores
theta = nodes.Dirichlet(n_colors * [0.5], plates=(n_bags,))

# Crear modelo observado 
# y es el modelo multinomial que genera los datos observados
y = nodes.Multinomial(n_trials, theta)

# Fijar los datos observados en el modelo
y.observe(marbles)

# Configurar e ejecutar inferencia variacional
# VB = Variational Bayes
Q = VB(y, theta)
# Actualizar las distribuciones aproximadas 1000 veces
Q.update(repeat=1000)

# Visualizar las distribuciones aprendidas
bpplt.hinton(theta)
bpplt.pyplot.title("Distribución aprendida de colores")
bpplt.pyplot.show()

# Simular nuevos datos usando las distribuciones aprendidas
marbles = nodes.Multinomial(n_trials, theta).random()
print("Nuevos datos generados con el modelo aprendido:")
print(marbles)
